#include "fused_mv_geo.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/device/device_select.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include <climits>

namespace {

constexpr int THREADS = 256;

// Column-vector transform. Keep the translation separate as in torch.mm(...) + t.
template<bool TRANSPOSE = false>
__device__ __forceinline__ float3 transform(float3 p, const float* R, const float* t)
{
    float q[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        float a = p.x * R[TRANSPOSE ? i : 3*i];
        a = fmaf(p.y, R[TRANSPOSE ? i+3 : 3*i+1], a);
        a = fmaf(p.z, R[TRANSPOSE ? i+6 : 3*i+2], a);
        q[i] = __fadd_rn(a, t[i]);
    }
    return make_float3(q[0], q[1], q[2]);
}

// Each optional pose stores the three rows of M followed by C and t.
// Keep both matmuls when comparing against multiview_utils.py in FP32.
__device__ __forceinline__ float3 throughWorld(float3 p, const float* src, const float* dst)
{
    return transform<true>(transform(p, src, src + 9), dst, dst + 12);
}

__device__ __forceinline__ float2 project(float3 p, const float* K)
{
    return make_float2(__fmul_rn(fmaxf(K[0], 1e-6f), p.x / p.z) + K[2],
                       __fmul_rn(fmaxf(K[4], 1e-6f), p.y / p.z) + K[5]);
}

__device__ __forceinline__ float3 unproject(float u, float v, float z, const float* K)
{
    return make_float3(((u - K[2]) / fmaxf(K[0], 1e-6f)) * z,
                       ((v - K[5]) / fmaxf(K[4], 1e-6f)) * z, z);
}

// Preserve normalize_uv -> grid_sample(align_corners=True, padding_mode="border").
// Rounding here can move an integer coordinate across a tap boundary.
__device__ __forceinline__ float sampleCoord(float x, int size)
{
    // CUDA tensor division by a Python scalar multiplies by its rounded reciprocal.
    const float inv = 1.f / float(max(size - 1, 1));
    const float norm = __fmul_rn(2.f * x, inv) - 1.f;
    return fminf(float(size - 1), fmaxf(0.f, ((norm + 1.f) * 0.5f) * (size - 1)));
}

__device__ __forceinline__ bool validTap(int i, const bool* valid, const float* depth)
{
    return valid[i] && depth[i] > 0.f;
}

__global__ void fusedMvGeoFilterKernel(
    int count, int width, int hn, int wn,
    const float* __restrict__ depth_ref, const bool* __restrict__ valid_ref,
    const float* __restrict__ depth_n, const float* __restrict__ alpha_n,
    const bool* __restrict__ valid_n, const float* K_ref_inv, const float* rel_R,
    const float* rel_t, const float* K_n, const float* inv_rel_R, const float* inv_rel_t,
    const float* K_ref, const float* poses, float near_plane, float pixel_noise_th,
    float max_rel_depth, float alpha_thr, uint8_t* flags, float* err_buf)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    flags[idx] = 0;
    err_buf[idx] = 0.f;
    const float d = depth_ref[idx];
    if (!valid_ref[idx] || !isfinite(d) || !(d > (poses ? 1e-4f : near_plane))) return;

    const float u = float(idx % width) + 0.5f;
    const float v = float(idx / width) + 0.5f;
    float3 pn;
    if (poses) {
        pn = throughWorld(unproject(u, v, d, K_ref), poses, poses + 15);
    } else {
        const float3 ray = make_float3(
            K_ref_inv[0]*u + K_ref_inv[1]*v + K_ref_inv[2],
            K_ref_inv[3]*u + K_ref_inv[4]*v + K_ref_inv[5], 1.f);
        pn = transform(make_float3(ray.x*d, ray.y*d, d), rel_R, rel_t);
    }
    if (!(pn.z > near_plane)) return;
    const float2 uv = project(pn, K_n);
    if (!(uv.x >= 0.5f && uv.x <= wn - 0.5f && uv.y >= 0.5f && uv.y <= hn - 0.5f)) return;

    // Erosion uses the original (unnormalized) coordinates, including zero-weight taps.
    const float px = uv.x - 0.5f, py = uv.y - 0.5f;
    const int x = int(floorf(px)), y = int(floorf(py));
    const int xx = min(x+1, wn-1), yy = min(y+1, hn-1);
    if (!validTap(y*wn+x, valid_n, depth_n) || !validTap(y*wn+xx, valid_n, depth_n) ||
        !validTap(yy*wn+x, valid_n, depth_n) || !validTap(yy*wn+xx, valid_n, depth_n)) return;

    const float sx = sampleCoord(px, wn), sy = sampleCoord(py, hn);
    const int x0 = int(floorf(sx)), y0 = int(floorf(sy));
    float dn = 0.f, alpha = 0.f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int ix = x0 + (k & 1), iy = y0 + (k >> 1);
        if (ix >= wn || iy >= hn) continue;
        const int j = iy * wn + ix;
        const float w = ((k & 1) ? sx - x0 : (x0 + 1) - sx)
                      * ((k & 2) ? sy - y0 : (y0 + 1) - sy);
        // Python zeroes invalid depth before sampling, even on a rounded-over tap.
        const float z = validTap(j, valid_n, depth_n) ? depth_n[j] : 0.f;
        dn = fmaf(z, w, dn);
        alpha = fmaf(alpha_n[j], w, alpha);
    }
    if (!(dn > 1e-4f && alpha >= alpha_thr)) return;
    const float3 q = unproject(uv.x, uv.y, dn, K_n);
    const float3 back = poses ? throughWorld(q, poses + 15, poses) : transform(q, inv_rel_R, inv_rel_t);
    if (!(back.z > near_plane)) return;
    // The cycle mask in multiview_utils has no relative-depth test.
    if (max_rel_depth > 0.f && !(fabsf(back.z - d) / fmaxf(d, 1e-6f) < max_rel_depth)) return;
    const float2 b = project(back, K_ref);
    const float du = b.x - u, dv = b.y - v;
    const float err = sqrtf(__fmul_rn(du, du) + __fmul_rn(dv, dv) + 1e-12f);
    if (!isfinite(err) || !(err < pixel_noise_th)) return;
    flags[idx] = 1;
    err_buf[idx] = err;
}

// Balanced halves round the domain up to the next even number of bits
// (at most 4*n). Restrict each permutation cycle to its members below n.
__device__ __forceinline__ uint32_t feistel_perm(uint32_t p, uint32_t n, uint64_t seed)
{
    const unsigned half_bits = (33u - __clz(n - 1)) / 2;
    const uint32_t mask = (1u << half_bits) - 1;
    do {
        uint32_t l = p >> half_bits, r = p & mask;
        #pragma unroll
        for (int round = 0; round < 4; ++round) {
            uint32_t f = r ^ uint32_t(seed >> (32 * (round & 1)));
            f += 0x9e3779b9u * (round + 1);
            f = (f ^ (f >> 16)) * 0x7feb352du;
            f = (f ^ (f >> 15)) * 0x846ca68bu;
            const uint32_t next = l ^ ((f ^ (f >> 16)) & mask);
            l = r;
            r = next;
        }
        p = (l << half_bits) | r;
    } while (p >= n);
    return p;
}

__global__ void subsample_survivors_kernel(const int* geo_idx, const int* d_n_geo,
    int max_samples, uint64_t seed, int* out_idx, int* d_n_actual)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_geo = *d_n_geo;
    const int n_take = min(n_geo, max_samples);
    if (tid == 0) *d_n_actual = n_take;
    if (tid >= max_samples) return;
    if (tid >= n_take) {
        out_idx[tid] = 0;  // Safe gather index for the inactive NCC tail.
        return;
    }
    const int p = n_geo <= max_samples ? tid : int(feistel_perm(tid, n_geo, seed));
    out_idx[tid] = geo_idx[p];
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
FusedMvGeoFilterCUDA(
    const torch::Tensor& depth_ref, const torch::Tensor& valid_ref,
    const torch::Tensor& depth_n, const torch::Tensor& alpha_n, const torch::Tensor& valid_n,
    const torch::Tensor& K_ref_inv, const torch::Tensor& rel_R, const torch::Tensor& rel_t,
    const torch::Tensor& K_n, const torch::Tensor& inv_rel_R, const torch::Tensor& inv_rel_t,
    const torch::Tensor& K_ref, float near_plane, float pixel_noise_th, float max_rel_depth,
    float alpha_thr, int max_samples, int64_t seed, bool use_device_subsample,
    c10::optional<torch::Tensor> world_poses)
{
    TORCH_CHECK(depth_ref.is_cuda(), "depth_ref must be CUDA");
    const c10::cuda::CUDAGuard guard(depth_ref.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto check = [&](const torch::Tensor& t, torch::ScalarType type, int64_t n) {
        TORCH_CHECK(t.device() == depth_ref.device() && t.scalar_type() == type &&
                    t.is_contiguous() && t.numel() == n,
                    "expected contiguous ", type, " tensor of size ", n, " on ", depth_ref.device());
    };
    for (auto img : {&depth_ref, &depth_n}) {
        TORCH_CHECK(img->dim() == 2 && img->numel() > 0 && img->numel() <= INT_MAX,
                    "expected nonempty H x W depth with int32 indices");
        check(*img, torch::kFloat32, img->numel());
    }
    TORCH_CHECK(valid_ref.sizes() == depth_ref.sizes() && valid_n.sizes() == depth_n.sizes()
                && alpha_n.sizes() == depth_n.sizes(), "image shape mismatch");
    check(valid_ref, torch::kBool, depth_ref.numel());
    check(valid_n, torch::kBool, depth_n.numel());
    check(alpha_n, torch::kFloat32, depth_n.numel());
    for (auto m : {&K_ref_inv, &rel_R, &K_n, &inv_rel_R, &K_ref}) check(*m, torch::kFloat32, 9);
    for (auto t : {&rel_t, &inv_rel_t}) check(*t, torch::kFloat32, 3);
    if (world_poses) check(*world_poses, torch::kFloat32, 30);
    TORCH_CHECK(max_samples >= 0, "max_samples must be nonnegative");

    const int n = depth_ref.numel();
    auto opts = depth_ref.options().dtype(torch::kInt32);
    auto flags = torch::empty({n}, opts.dtype(torch::kUInt8));
    auto err = torch::empty_like(depth_ref);
    auto geo_idx = torch::empty({n}, opts);
    auto n_geo = torch::empty({1}, opts);
    fusedMvGeoFilterKernel<<<1 + (n - 1) / THREADS, THREADS, 0, stream>>>(
        n, depth_ref.size(1), depth_n.size(0), depth_n.size(1),
        depth_ref.data_ptr<float>(), valid_ref.data_ptr<bool>(), depth_n.data_ptr<float>(),
        alpha_n.data_ptr<float>(), valid_n.data_ptr<bool>(), K_ref_inv.data_ptr<float>(),
        rel_R.data_ptr<float>(), rel_t.data_ptr<float>(), K_n.data_ptr<float>(),
        inv_rel_R.data_ptr<float>(), inv_rel_t.data_ptr<float>(), K_ref.data_ptr<float>(),
        world_poses ? world_poses->data_ptr<float>() : nullptr,
        near_plane, pixel_noise_th, max_rel_depth, alpha_thr, flags.data_ptr<uint8_t>(), err.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    size_t bytes = 0;
    auto select = [&](void* scratch) {
        C10_CUDA_CHECK(cub::DeviceSelect::Flagged(scratch, bytes, cub::CountingInputIterator<int>(0),
            flags.data_ptr<uint8_t>(), geo_idx.data_ptr<int>(), n_geo.data_ptr<int>(), n, stream));
    };
    select(nullptr);
    auto scratch = torch::empty({static_cast<int64_t>(bytes)}, flags.options());
    select(scratch.data_ptr());

    if (!use_device_subsample) return std::make_tuple(geo_idx, n_geo, err, geo_idx, n_geo);
    auto out_idx = torch::empty({max_samples}, opts);
    auto n_actual = torch::empty({1}, opts);
    subsample_survivors_kernel<<<1 + (max_samples - 1) / THREADS, THREADS, 0, stream>>>(
        geo_idx.data_ptr<int>(), n_geo.data_ptr<int>(), max_samples, seed,
        out_idx.data_ptr<int>(), n_actual.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(geo_idx, n_geo, err, out_idx, n_actual);
}
