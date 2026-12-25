#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int ADAM_THREADS = 256;

__global__ void sparseAdamStepKernel(
    const int64_t total,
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
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (tid >= total) return;

    const int64_t row = tid / D;
    if (!visible[row]) return;

    const float g = grad[tid];
    if (!isfinite(g)) return;

    float m = beta1 * exp_avg[tid] + (1.0f - beta1) * g;
    float v = beta2 * exp_avg_sq[tid] + (1.0f - beta2) * g * g;
    exp_avg[tid] = m;
    exp_avg_sq[tid] = v;

    float denom = sqrtf(v) * inv_bc2_sqrt + eps;
    param[tid] -= step_size * (m / denom);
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

    const int blocks = static_cast<int>((total + ADAM_THREADS - 1) / ADAM_THREADS);
    sparseAdamStepKernel<<<blocks, ADAM_THREADS>>>(
        total, D,
        param.data_ptr<float>(),
        grad.data_ptr<float>(),
        exp_avg.data_ptr<float>(),
        exp_avg_sq.data_ptr<float>(),
        visible.contiguous().data_ptr<bool>(),
        step_size, beta1, beta2, inv_bc2_sqrt, eps);
}
