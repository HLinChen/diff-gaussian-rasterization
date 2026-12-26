#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int ADAM_THREADS = 256;
constexpr int ROWS_PER_BLOCK = 32;

// 32-row-per-block warp-ballot sparse Adam:
// Eliminates the 64-bit integer division `tid / D` across 103M elements and skips
// entire 32-row blocks when no Gaussian in the tile is visible (~85% invisible).
__global__ void sparseAdamStepKernel(
    const int64_t N,
    const int64_t D,
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    const bool* __restrict__ visible,
    const float step_size,
    const float beta1,
    const float beta2,
    const float inv_bc2_sqrt,
    const float eps)
{
    __shared__ uint32_t s_vis_mask;
    const int64_t row_base = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK;
    if (threadIdx.x < ROWS_PER_BLOCK) {
        const int64_t r = row_base + threadIdx.x;
        const bool v = (r < N) ? visible[r] : false;
        const uint32_t mask = __ballot_sync(0xffffffffu, v);
        if (threadIdx.x == 0) {
            s_vis_mask = mask;
        }
    }
    __syncthreads();

    uint32_t mask = s_vis_mask;
    if (mask == 0u) return;

    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;

    // Distribute active rows across the 8 warps (32 lanes/warp -> coalesced along D).
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int num_warps = ADAM_THREADS >> 5;

    int active_idx = 0;
    while (mask != 0u) {
        const int bit = __ffs(mask) - 1;
        mask &= (mask - 1u);
        if ((active_idx % num_warps) == warp_id) {
            const int64_t row = row_base + bit;
            const int64_t base = row * D;
            for (int64_t c = lane_id; c < D; c += 32) {
                const int64_t idx = base + c;
                const float g = grad[idx];
                if (!isfinite(g)) continue;

                float m = beta1 * exp_avg[idx] + one_minus_b1 * g;
                float v = beta2 * exp_avg_sq[idx] + one_minus_b2 * g * g;
                exp_avg[idx] = m;
                exp_avg_sq[idx] = v;

                float denom = sqrtf(v) * inv_bc2_sqrt + eps;
                param[idx] -= step_size * (m / denom);
            }
        }
        ++active_idx;
    }
}

} // namespace

void SparseAdamStepCUDA(
    torch::Tensor& param,
    const torch::Tensor& grad,
    torch::Tensor& exp_avg,
    torch::Tensor& exp_avg_sq,
    const torch::Tensor& visible,
    const int64_t step,
    const float lr,
    const float beta1,
    const float beta2,
    const float eps)
{
    TORCH_CHECK(step >= 1, "SparseAdamStepCUDA requires step >= 1");
    TORCH_CHECK(param.is_cuda() && param.is_contiguous() && param.dtype() == torch::kFloat32,
                "param must be contiguous float32 CUDA");
    TORCH_CHECK(grad.is_cuda() && grad.is_contiguous() && grad.dtype() == torch::kFloat32,
                "grad must be contiguous float32 CUDA");
    TORCH_CHECK(exp_avg.is_cuda() && exp_avg.is_contiguous() && exp_avg.dtype() == torch::kFloat32,
                "exp_avg must be contiguous float32 CUDA");
    TORCH_CHECK(exp_avg_sq.is_cuda() && exp_avg_sq.is_contiguous() && exp_avg_sq.dtype() == torch::kFloat32,
                "exp_avg_sq must be contiguous float32 CUDA");
    TORCH_CHECK(visible.is_cuda() && visible.dtype() == torch::kBool, "visible must be CUDA bool");
    TORCH_CHECK(param.device() == grad.device() && param.device() == exp_avg.device() &&
                param.device() == exp_avg_sq.device() && param.device() == visible.device(),
                "all SparseAdamStepCUDA tensors must reside on the same CUDA device");

    const int64_t N = visible.size(0);
    const int64_t total = param.numel();
    TORCH_CHECK(grad.numel() == total && exp_avg.numel() == total && exp_avg_sq.numel() == total,
                "param/grad/exp_avg/exp_avg_sq numel mismatch");
    if (N == 0 || total == 0 || lr == 0.0f) return;
    TORCH_CHECK(total % N == 0, "param.numel() must be divisible by visible.size(0)");
    const int64_t D = total / N;

    const double bc1 = 1.0 - std::pow(static_cast<double>(beta1), static_cast<double>(step));
    const double bc2 = 1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(step));
    const float step_size = static_cast<float>(static_cast<double>(lr) / bc1);
    const float inv_bc2_sqrt = static_cast<float>(1.0 / std::sqrt(bc2));

    const int blocks = static_cast<int>((N + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK);
    auto stream = at::cuda::getCurrentCUDAStream();
    sparseAdamStepKernel<<<blocks, ADAM_THREADS, 0, stream>>>(
        N, D,
        param.data_ptr<float>(),
        grad.data_ptr<float>(),
        exp_avg.data_ptr<float>(),
        exp_avg_sq.data_ptr<float>(),
        visible.contiguous().data_ptr<bool>(),
        step_size, beta1, beta2, inv_bc2_sqrt, eps);
}
