#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

// Exact 11-tap Gaussian weights for window_size=11, sigma=1.5 (normalized to sum=1.0).
// Matches tools/loss_utils.py::gaussian(11, 1.5).
__constant__ float c_g11[11] = {
    0.001028380123898387f,
    0.0075987582094967365f,
    0.036000773310661316f,
    0.10936068743467331f,
    0.21300552785396576f,
    0.26601171493530273f,
    0.21300552785396576f,
    0.10936068743467331f,
    0.036000773310661316f,
    0.0075987582094967365f,
    0.001028380123898387f
};

constexpr int BX = 16;
constexpr int BY = 16;
constexpr int PAD = 5;
constexpr int HALO_X = BX + 2 * PAD; // 26
constexpr int HALO_Y = BY + 2 * PAD; // 26

__global__ void fusedSSIMForwardKernel(
    const int C, const int H, const int W,
    const float C1, const float C2,
    const float* __restrict__ img1,      // [B*C, H, W]
    const float* __restrict__ img2,      // [B*C, H, W]
    float* __restrict__ ssim_map,        // [B*C, H, W]
    float* __restrict__ dm_dmu1,         // [B*C, H, W]
    float* __restrict__ dm_dm11,         // [B*C, H, W]
    float* __restrict__ dm_dm12)         // [B*C, H, W]
{
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BX + tx;
    const int bx = blockIdx.x * BX;
    const int by = blockIdx.y * BY;
    const int ch = blockIdx.z;
    const int plane_off = ch * H * W;

    __shared__ float s_x[HALO_Y][HALO_X];
    __shared__ float s_y[HALO_Y][HALO_X];

    // Cooperatively load 26x26 halo (676 pixels across 256 threads -> <= 3 loads/thread)
    for (int idx = tid; idx < HALO_Y * HALO_X; idx += BX * BY) {
        const int sy = idx / HALO_X;
        const int sx = idx - sy * HALO_X;
        const int gy = by + sy - PAD;
        const int gx = bx + sx - PAD;
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            const int off = plane_off + gy * W + gx;
            s_x[sy][sx] = img1[off];
            s_y[sy][sx] = img2[off];
        } else {
            s_x[sy][sx] = 0.0f;
            s_y[sy][sx] = 0.0f;
        }
    }
    __syncthreads();

    // Horizontal 1D Gaussian blur over 26 rows x 16 cols (2 rows/thread) -> 5 channels in SMEM
    __shared__ float h_mu1[HALO_Y][BX];
    __shared__ float h_mu2[HALO_Y][BX];
    __shared__ float h_m11[HALO_Y][BX];
    __shared__ float h_m22[HALO_Y][BX];
    __shared__ float h_m12[HALO_Y][BX];

    for (int sy = ty; sy < HALO_Y; sy += BY) {
        float r1 = 0.0f, r2 = 0.0f, r11 = 0.0f, r22 = 0.0f, r12 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            const float w = c_g11[k];
            const float vx = s_x[sy][tx + k];
            const float vy = s_y[sy][tx + k];
            r1  += w * vx;
            r2  += w * vy;
            r11 += w * vx * vx;
            r22 += w * vy * vy;
            r12 += w * vx * vy;
        }
        h_mu1[sy][tx] = r1;
        h_mu2[sy][tx] = r2;
        h_m11[sy][tx] = r11;
        h_m22[sy][tx] = r22;
        h_m12[sy][tx] = r12;
    }
    __syncthreads();

    const int gx = bx + tx;
    const int gy = by + ty;
    if (gx >= W || gy >= H) return;

    // Vertical 1D Gaussian blur
    float mu1 = 0.0f, mu2 = 0.0f, m11 = 0.0f, m22 = 0.0f, m12 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 11; ++k) {
        const float w = c_g11[k];
        mu1 += w * h_mu1[ty + k][tx];
        mu2 += w * h_mu2[ty + k][tx];
        m11 += w * h_m11[ty + k][tx];
        m22 += w * h_m22[ty + k][tx];
        m12 += w * h_m12[ty + k][tx];
    }

    const float mu1_sq = mu1 * mu1;
    const float mu2_sq = mu2 * mu2;
    const float mu1_mu2 = mu1 * mu2;
    const float s1_sq = m11 - mu1_sq;
    const float s2_sq = m22 - mu2_sq;
    const float s12 = m12 - mu1_mu2;

    const float N1 = 2.0f * mu1_mu2 + C1;
    const float N2 = 2.0f * s12 + C2;
    const float D1 = mu1_sq + mu2_sq + C1;
    const float D2 = s1_sq + s2_sq + C2;
    const float inv_D1 = 1.0f / D1;
    const float inv_D2 = 1.0f / D2;
    const float S = (N1 * inv_D1) * (N2 * inv_D2);

    const int out_off = plane_off + gy * W + gx;
    ssim_map[out_off] = S;

    if (dm_dmu1 != nullptr) {
        const float dS_ds1 = -S * inv_D2;
        const float dS_ds12 = 2.0f * N1 * inv_D1 * inv_D2;
        const float dS_dmu1_dir = (2.0f * mu2 - 2.0f * mu1 * (N1 * inv_D1)) * (N2 * inv_D1 * inv_D2);
        dm_dmu1[out_off] = dS_dmu1_dir - 2.0f * mu1 * dS_ds1 - mu2 * dS_ds12;
        dm_dm11[out_off] = dS_ds1;
        dm_dm12[out_off] = dS_ds12;
    }
}

__global__ void fusedSSIMBackwardKernel(
    const int C, const int H, const int W,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    const float* __restrict__ dL_dmap,
    const float* __restrict__ dm_dmu1,
    const float* __restrict__ dm_dm11,
    const float* __restrict__ dm_dm12,
    float* __restrict__ dL_dimg1)
{
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BX + tx;
    const int bx = blockIdx.x * BX;
    const int by = blockIdx.y * BY;
    const int ch = blockIdx.z;
    const int plane_off = ch * H * W;

    __shared__ float s_g1[HALO_Y][HALO_X];
    __shared__ float s_g11[HALO_Y][HALO_X];
    __shared__ float s_g12[HALO_Y][HALO_X];

    for (int idx = tid; idx < HALO_Y * HALO_X; idx += BX * BY) {
        const int sy = idx / HALO_X;
        const int sx = idx - sy * HALO_X;
        const int gy = by + sy - PAD;
        const int gx = bx + sx - PAD;
        if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
            const int off = plane_off + gy * W + gx;
            const float dl = dL_dmap[off];
            s_g1[sy][sx]  = dl * dm_dmu1[off];
            s_g11[sy][sx] = dl * dm_dm11[off];
            s_g12[sy][sx] = dl * dm_dm12[off];
        } else {
            s_g1[sy][sx]  = 0.0f;
            s_g11[sy][sx] = 0.0f;
            s_g12[sy][sx] = 0.0f;
        }
    }
    __syncthreads();

    __shared__ float h_g1[HALO_Y][BX];
    __shared__ float h_g11[HALO_Y][BX];
    __shared__ float h_g12[HALO_Y][BX];

    for (int sy = ty; sy < HALO_Y; sy += BY) {
        float r1 = 0.0f, r11 = 0.0f, r12 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 11; ++k) {
            const float w = c_g11[k];
            r1  += w * s_g1[sy][tx + k];
            r11 += w * s_g11[sy][tx + k];
            r12 += w * s_g12[sy][tx + k];
        }
        h_g1[sy][tx]  = r1;
        h_g11[sy][tx] = r11;
        h_g12[sy][tx] = r12;
    }
    __syncthreads();

    const int gx = bx + tx;
    const int gy = by + ty;
    if (gx >= W || gy >= H) return;

    float g1 = 0.0f, g11 = 0.0f, g12 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 11; ++k) {
        const float w = c_g11[k];
        g1  += w * h_g1[ty + k][tx];
        g11 += w * h_g11[ty + k][tx];
        g12 += w * h_g12[ty + k][tx];
    }

    const int off = plane_off + gy * W + gx;
    dL_dimg1[off] = g1 + 2.0f * img1[off] * g11 + img2[off] * g12;
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
FusedSSIMForwardCUDA(
    const torch::Tensor& img1,
    const torch::Tensor& img2,
    const float C1,
    const float C2,
    const bool need_grad)
{
    TORCH_CHECK(img1.is_cuda() && img2.is_cuda(), "fused_ssim requires CUDA tensors");
    TORCH_CHECK(img1.dtype() == torch::kFloat32 && img2.dtype() == torch::kFloat32, "fused_ssim requires float32");
    TORCH_CHECK(img1.sizes() == img2.sizes(), "fused_ssim img1/img2 shape mismatch");
    TORCH_CHECK(img1.dim() == 3 || img1.dim() == 4, "fused_ssim expects [C,H,W] or [B,C,H,W]");

    auto x = img1.contiguous();
    auto y = img2.contiguous();
    const int H = static_cast<int>(x.size(-2));
    const int W = static_cast<int>(x.size(-1));
    const int planes = static_cast<int>(x.numel() / (H * W));

    auto ssim_map = torch::empty_like(x);
    auto dm_dmu1 = need_grad ? torch::empty_like(x) : torch::empty({0}, x.options());
    auto dm_dm11 = need_grad ? torch::empty_like(x) : torch::empty({0}, x.options());
    auto dm_dm12 = need_grad ? torch::empty_like(x) : torch::empty({0}, x.options());

    if (planes > 0 && H > 0 && W > 0) {
        dim3 grid((W + BX - 1) / BX, (H + BY - 1) / BY, planes);
        dim3 block(BX, BY, 1);
        auto stream = at::cuda::getCurrentCUDAStream();
        fusedSSIMForwardKernel<<<grid, block, 0, stream>>>(
            planes, H, W, C1, C2,
            x.data_ptr<float>(),
            y.data_ptr<float>(),
            ssim_map.data_ptr<float>(),
            need_grad ? dm_dmu1.data_ptr<float>() : nullptr,
            need_grad ? dm_dm11.data_ptr<float>() : nullptr,
            need_grad ? dm_dm12.data_ptr<float>() : nullptr);
    }
    return std::make_tuple(ssim_map, dm_dmu1, dm_dm11, dm_dm12);
}

torch::Tensor FusedSSIMBackwardCUDA(
    const torch::Tensor& img1,
    const torch::Tensor& img2,
    const torch::Tensor& dL_dmap,
    const torch::Tensor& dm_dmu1,
    const torch::Tensor& dm_dm11,
    const torch::Tensor& dm_dm12)
{
    auto x = img1.contiguous();
    auto y = img2.contiguous();
    auto dl = dL_dmap.contiguous();
    const int H = static_cast<int>(x.size(-2));
    const int W = static_cast<int>(x.size(-1));
    const int planes = static_cast<int>(x.numel() / (H * W));

    auto dL_dimg1 = torch::empty_like(x);
    if (planes > 0 && H > 0 && W > 0) {
        dim3 grid((W + BX - 1) / BX, (H + BY - 1) / BY, planes);
        dim3 block(BX, BY, 1);
        auto stream = at::cuda::getCurrentCUDAStream();
        fusedSSIMBackwardKernel<<<grid, block, 0, stream>>>(
            planes, H, W,
            x.data_ptr<float>(),
            y.data_ptr<float>(),
            dl.data_ptr<float>(),
            dm_dmu1.contiguous().data_ptr<float>(),
            dm_dm11.contiguous().data_ptr<float>(),
            dm_dm12.contiguous().data_ptr<float>(),
            dL_dimg1.data_ptr<float>());
    }
    return dL_dimg1;
}
