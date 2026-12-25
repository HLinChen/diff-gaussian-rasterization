#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cfloat>

namespace {

constexpr int F3D_THREADS = 256;
constexpr int F3D_CAM_TILE = 64;

__global__ void compute3DFilterKernel(
    const int N,
    const int C,
    const float* __restrict__ xyz,      // [N, 3]
    const float* __restrict__ cam_R,    // [C, 9] row-major M = wvt[:3, :3]
    const float* __restrict__ cam_t,    // [C, 3] t = wvt[3, :3]
    const float* __restrict__ cam_bx,   // [C]
    const float* __restrict__ cam_by,   // [C]
    float* __restrict__ out_dist,       // [N]
    bool* __restrict__ out_valid)       // [N]
{
    __shared__ float s_R[F3D_CAM_TILE][9];
    __shared__ float s_t[F3D_CAM_TILE][3];
    __shared__ float s_bx[F3D_CAM_TILE];
    __shared__ float s_by[F3D_CAM_TILE];

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    if (idx < N) {
        px = xyz[3 * idx + 0];
        py = xyz[3 * idx + 1];
        pz = xyz[3 * idx + 2];
    }

    float min_z = INFINITY;
    bool any_valid = false;

    for (int tile_start = 0; tile_start < C; tile_start += F3D_CAM_TILE) {
        const int tile_len = min(F3D_CAM_TILE, C - tile_start);
        const int tid = threadIdx.x;
        if (tid < tile_len) {
            const int c = tile_start + tid;
            const float* R_ptr = cam_R + 9 * c;
            #pragma unroll
            for (int k = 0; k < 9; ++k) {
                s_R[tid][k] = R_ptr[k];
            }
            const float* t_ptr = cam_t + 3 * c;
            s_t[tid][0] = t_ptr[0];
            s_t[tid][1] = t_ptr[1];
            s_t[tid][2] = t_ptr[2];
            s_bx[tid] = cam_bx[c];
            s_by[tid] = cam_by[c];
        }
        __syncthreads();

        if (idx < N) {
            for (int j = 0; j < tile_len; ++j) {
                // xyz_cam = xyz @ M + t  (row-major M[row, col] = s_R[j][row * 3 + col])
                const float z = px * s_R[j][2] + py * s_R[j][5] + pz * s_R[j][8] + s_t[j][2];
                if (z > 0.2f) {
                    const float x = px * s_R[j][0] + py * s_R[j][3] + pz * s_R[j][6] + s_t[j][0];
                    const float y = px * s_R[j][1] + py * s_R[j][4] + pz * s_R[j][7] + s_t[j][1];
                    const float inv_z = 1.0f / z;
                    if (fabsf(x * inv_z) <= s_bx[j] && fabsf(y * inv_z) <= s_by[j]) {
                        if (z < min_z) min_z = z;
                        any_valid = true;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (idx < N) {
        out_dist[idx] = min_z;
        out_valid[idx] = any_valid;
    }
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor> Compute3DFilterCUDA(
    const torch::Tensor& xyz,
    const torch::Tensor& cam_R,
    const torch::Tensor& cam_t,
    const torch::Tensor& cam_bx,
    const torch::Tensor& cam_by)
{
    TORCH_CHECK(xyz.is_cuda() && xyz.ndimension() == 2 && xyz.size(1) == 3, "xyz must be CUDA [N, 3]");
    TORCH_CHECK(cam_R.is_cuda() && cam_t.is_cuda() && cam_bx.is_cuda() && cam_by.is_cuda(),
                "camera tensors must be CUDA");
    TORCH_CHECK(xyz.device() == cam_R.device() && xyz.device() == cam_t.device() &&
                xyz.device() == cam_bx.device() && xyz.device() == cam_by.device(),
                "all Compute3DFilterCUDA tensors must reside on the same CUDA device");
    const int N = static_cast<int>(xyz.size(0));
    const int C = static_cast<int>(cam_t.size(0));
    TORCH_CHECK(cam_R.numel() == C * 9 && cam_t.ndimension() == 2 && cam_t.size(1) == 3 &&
                cam_bx.numel() == C && cam_by.numel() == C,
                "invalid camera tensor shapes in Compute3DFilterCUDA");

    auto xyz_c = xyz.to(torch::kFloat32).contiguous();
    auto R_c = cam_R.to(torch::kFloat32).contiguous();
    auto t_c = cam_t.to(torch::kFloat32).contiguous();
    auto bx_c = cam_bx.to(torch::kFloat32).contiguous();
    auto by_c = cam_by.to(torch::kFloat32).contiguous();

    auto out_dist = torch::empty({N}, xyz_c.options());
    auto out_valid = torch::empty({N}, xyz_c.options().dtype(torch::kBool));

    if (N > 0) {
        const int blocks = (N + F3D_THREADS - 1) / F3D_THREADS;
        compute3DFilterKernel<<<blocks, F3D_THREADS>>>(
            N, C,
            xyz_c.data_ptr<float>(),
            R_c.data_ptr<float>(),
            t_c.data_ptr<float>(),
            bx_c.data_ptr<float>(),
            by_c.data_ptr<float>(),
            out_dist.data_ptr<float>(),
            out_valid.data_ptr<bool>());
    }
    return std::make_tuple(out_dist, out_valid);
}
