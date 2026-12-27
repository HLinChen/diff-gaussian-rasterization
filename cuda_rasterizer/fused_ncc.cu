#include "fused_ncc.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int NCC_THREADS = 256;
constexpr int WARPS_PER_BLOCK = NCC_THREADS / 32; // 8 patches per block
constexpr int MAX_PATCH_P = 64;

__device__ __forceinline__ float warpSum(float v)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return __shfl_sync(0xffffffffu, v, 0);
}

__device__ __forceinline__ float sampleBilinearGray(
    const float* __restrict__ img, int H, int W, float u, float v)
{
    float ix = u - 0.5f;
    float iy = v - 0.5f;
    ix = fminf(fmaxf(ix, 0.0f), static_cast<float>(W - 1));
    iy = fminf(fmaxf(iy, 0.0f), static_cast<float>(H - 1));
    int x0 = static_cast<int>(floorf(ix));
    int y0 = static_cast<int>(floorf(iy));
    int x1 = min(x0 + 1, W - 1);
    int y1 = min(y0 + 1, H - 1);
    float fx = ix - static_cast<float>(x0);
    float fy = iy - static_cast<float>(y0);

    float v00 = img[y0 * W + x0];
    if (fx == 0.0f && fy == 0.0f) return v00; // exact integer-center fast path (mv_ncc_step == 1.0)
    float v01 = img[y0 * W + x1];
    float v10 = img[y1 * W + x0];
    float v11 = img[y1 * W + x1];
    float top = v00 + fx * (v01 - v00);
    float bot = v10 + fx * (v11 - v10);
    return top + fy * (bot - top);
}

__device__ __forceinline__ void sampleBilinearGrayWithGrad(
    const float* __restrict__ img, int H, int W, float u, float v,
    float& val, float& du, float& dv)
{
    float ix_raw = u - 0.5f;
    float iy_raw = v - 0.5f;
    bool in_x = (ix_raw > 0.0f) && (ix_raw < static_cast<float>(W - 1));
    bool in_y = (iy_raw > 0.0f) && (iy_raw < static_cast<float>(H - 1));
    float ix = fminf(fmaxf(ix_raw, 0.0f), static_cast<float>(W - 1));
    float iy = fminf(fmaxf(iy_raw, 0.0f), static_cast<float>(H - 1));
    int x0 = static_cast<int>(floorf(ix));
    int y0 = static_cast<int>(floorf(iy));
    int x1 = min(x0 + 1, W - 1);
    int y1 = min(y0 + 1, H - 1);
    float fx = ix - static_cast<float>(x0);
    float fy = iy - static_cast<float>(y0);

    float v00 = img[y0 * W + x0];
    float v01 = img[y0 * W + x1];
    float v10 = img[y1 * W + x0];
    float v11 = img[y1 * W + x1];
    float top = v00 + fx * (v01 - v00);
    float bot = v10 + fx * (v11 - v10);
    val = top + fy * (bot - top);
    du = in_x ? ((1.0f - fy) * (v01 - v00) + fy * (v11 - v10)) : 0.0f;
    dv = in_y ? ((1.0f - fx) * (v10 - v00) + fx * (v11 - v01)) : 0.0f;
}

__device__ __forceinline__ void computeHomographyFast(
    const float* __restrict__ s_Hinf,    // [9] = K_nei @ R_rel @ K_ref_inv
    const float* __restrict__ s_epi,     // [3] = K_nei @ t_rel
    const float* __restrict__ s_Kr_inv,  // [9]
    float nx, float ny, float nz, float d_plane, float eps,
    float H[9])
{
    const float d_safe = (fabsf(d_plane) > eps) ? d_plane : eps;
    const float inv_d = 1.0f / d_safe;
    // nk = (n^T @ K_ref_inv) / d_safe
    const float nk0 = (nx * s_Kr_inv[0] + ny * s_Kr_inv[3] + nz * s_Kr_inv[6]) * inv_d;
    const float nk1 = (nx * s_Kr_inv[1] + ny * s_Kr_inv[4] + nz * s_Kr_inv[7]) * inv_d;
    const float nk2 = (nx * s_Kr_inv[2] + ny * s_Kr_inv[5] + nz * s_Kr_inv[8]) * inv_d;

    H[0] = s_Hinf[0] + s_epi[0] * nk0;
    H[1] = s_Hinf[1] + s_epi[0] * nk1;
    H[2] = s_Hinf[2] + s_epi[0] * nk2;
    H[3] = s_Hinf[3] + s_epi[1] * nk0;
    H[4] = s_Hinf[4] + s_epi[1] * nk1;
    H[5] = s_Hinf[5] + s_epi[1] * nk2;
    H[6] = s_Hinf[6] + s_epi[2] * nk0;
    H[7] = s_Hinf[7] + s_epi[2] * nk1;
    H[8] = s_Hinf[8] + s_epi[2] * nk2;
}

__device__ __forceinline__ void initSharedCamera(
    const int tid, const int P,
    const float* __restrict__ offsets,
    const float* __restrict__ K_ref_inv,
    const float* __restrict__ K_nei,
    const float* __restrict__ R_rel,
    const float* __restrict__ t_rel,
    float* s_off_u, float* s_off_v,
    float* s_Kr_inv, float* s_Kn, float* s_R, float* s_t,
    float* s_Hinf, float* s_epi)
{
    if (tid < P) {
        s_off_u[tid] = offsets[2 * tid + 0];
        s_off_v[tid] = offsets[2 * tid + 1];
    }
    if (tid < 9) {
        s_Kr_inv[tid] = K_ref_inv[tid];
        s_Kn[tid] = K_nei[tid];
        s_R[tid] = R_rel[tid];
    }
    if (tid < 3) {
        s_t[tid] = t_rel[tid];
    }
    __syncthreads();

    if (tid < 9) {
        const int r = tid / 3;
        const int c = tid % 3;
        float kr0 = s_Kn[r * 3 + 0] * s_R[0] + s_Kn[r * 3 + 1] * s_R[3] + s_Kn[r * 3 + 2] * s_R[6];
        float kr1 = s_Kn[r * 3 + 0] * s_R[1] + s_Kn[r * 3 + 1] * s_R[4] + s_Kn[r * 3 + 2] * s_R[7];
        float kr2 = s_Kn[r * 3 + 0] * s_R[2] + s_Kn[r * 3 + 1] * s_R[5] + s_Kn[r * 3 + 2] * s_R[8];
        s_Hinf[tid] = kr0 * s_Kr_inv[0 * 3 + c] + kr1 * s_Kr_inv[1 * 3 + c] + kr2 * s_Kr_inv[2 * 3 + c];
    }
    if (tid < 3) {
        s_epi[tid] = s_Kn[tid * 3 + 0] * s_t[0] + s_Kn[tid * 3 + 1] * s_t[1] + s_Kn[tid * 3 + 2] * s_t[2];
    }
    __syncthreads();
}

// 1-warp-per-patch forward kernel: each lane handles <= 2 taps (P <= 64) purely in registers,
// eliminating local-memory spills and coalescing image fetches within each patch window.
template<int TP>
__global__ void fusedBilateralNCCForwardKernel(
    const int Ns, const int* __restrict__ d_n_actual,
    const int P_in,
    const int center_idx,
    const int H_r, const int W_r,
    const int H_n, const int W_n,
    const float* __restrict__ gray_ref,
    const float* __restrict__ gray_nei,
    const float* __restrict__ uv_ref,
    const float* __restrict__ offsets,
    const float* __restrict__ K_ref_inv,
    const float* __restrict__ K_nei,
    const float* __restrict__ R_rel,
    const float* __restrict__ t_rel,
    const float* __restrict__ n_cam_ref,
    const float* __restrict__ d_plane,
    const float* __restrict__ w_geo,
    const bool* __restrict__ geo_ok,
    const bool bilateral,
    const float sigma_color,
    const float ncc_min_corr,
    const float ncc_min_var,
    const bool ncc_square,
    const float eps,
    float* __restrict__ out_resid,
    uint8_t* __restrict__ out_valid)
{
    // Only a uniform block exit is safe before initSharedCamera's barriers.
    const int n_act = d_n_actual ? min(Ns, *d_n_actual) : Ns;
    if (static_cast<int>(blockIdx.x * WARPS_PER_BLOCK) >= n_act) return;
    const int P = (TP > 0) ? TP : P_in;
    __shared__ float s_off_u[MAX_PATCH_P];
    __shared__ float s_off_v[MAX_PATCH_P];
    __shared__ float s_Kr_inv[9];
    __shared__ float s_Kn[9];
    __shared__ float s_R[9];
    __shared__ float s_t[3];
    __shared__ float s_Hinf[9];
    __shared__ float s_epi[3];

    const int tid = threadIdx.x;
    initSharedCamera(tid, P, offsets, K_ref_inv, K_nei, R_rel, t_rel,
                     s_off_u, s_off_v, s_Kr_inv, s_Kn, s_R, s_t, s_Hinf, s_epi);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int idx = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (idx >= n_act) return;

    if (!geo_ok[idx]) {
        if (lane == 0) {
            out_resid[idx] = 0.0f;
            out_valid[idx] = 0;
        }
        return;
    }

    const float u0 = uv_ref[2 * idx + 0];
    const float v0 = uv_ref[2 * idx + 1];
    const float nx = n_cam_ref[3 * idx + 0];
    const float ny = n_cam_ref[3 * idx + 1];
    const float nz = n_cam_ref[3 * idx + 2];
    const float dp = d_plane[idx];

    float H[9];
    computeHomographyFast(s_Hinf, s_epi, s_Kr_inv, nx, ny, nz, dp, eps, H);

    float rv[2] = {0.0f, 0.0f};
    float nv[2] = {0.0f, 0.0f};
    bool ok = true;

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int p = lane + k * 32;
        if (p < P) {
            const float ur = u0 + s_off_u[p];
            const float vr = v0 + s_off_v[p];
            if (ur < 0.5f || ur > static_cast<float>(W_r) - 0.5f ||
                vr < 0.5f || vr > static_cast<float>(H_r) - 0.5f) {
                ok = false;
            } else {
                const float qx = H[0] * ur + H[1] * vr + H[2];
                const float qy = H[3] * ur + H[4] * vr + H[5];
                const float qz = H[6] * ur + H[7] * vr + H[8];
                if (fabsf(qz) <= eps) {
                    ok = false;
                } else {
                    const float inv_qz = 1.0f / qz;
                    const float un = qx * inv_qz;
                    const float vn = qy * inv_qz;
                    if (un < 0.5f || un > static_cast<float>(W_n) - 0.5f ||
                        vn < 0.5f || vn > static_cast<float>(H_n) - 0.5f) {
                        ok = false;
                    } else {
                        rv[k] = sampleBilinearGray(gray_ref, H_r, W_r, ur, vr);
                        nv[k] = sampleBilinearGray(gray_nei, H_n, W_n, un, vn);
                        if (!isfinite(nv[k])) ok = false;
                    }
                }
            }
        }
    }

    if (!__all_sync(0xffffffffu, ok)) {
        if (lane == 0) {
            out_resid[idx] = 0.0f;
            out_valid[idx] = 0;
        }
        return;
    }

    const float ref_c_src = (center_idx < 32) ? rv[0] : rv[1];
    const float ref_c = __shfl_sync(0xffffffffu, ref_c_src, center_idx & 31);

    const bool use_bilat = bilateral && (sigma_color > 0.0f);
    const float inv_2sig2 = use_bilat ? (1.0f / (2.0f * sigma_color * sigma_color + 1e-12f)) : 0.0f;

    float w_loc[2] = {0.0f, 0.0f};
    float w_sum_loc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int p = lane + k * 32;
        if (p < P) {
            float wp = 1.0f;
            if (use_bilat) {
                float diff = rv[k] - ref_c;
                wp = expf(-diff * diff * inv_2sig2);
            }
            w_loc[k] = wp;
            w_sum_loc += wp;
        }
    }

    const float w_sum = warpSum(w_sum_loc);
    const bool fallback_unif = (w_sum <= eps);
    const float inv_wsum = fallback_unif ? (1.0f / static_cast<float>(P)) : (1.0f / w_sum);

    float ma_loc = 0.0f, mb_loc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int p = lane + k * 32;
        if (p < P) {
            float wn = fallback_unif ? inv_wsum : (w_loc[k] * inv_wsum);
            w_loc[k] = wn;
            ma_loc += wn * rv[k];
            mb_loc += wn * nv[k];
        }
    }
    const float mean_a = warpSum(ma_loc);
    const float mean_b = warpSum(mb_loc);

    float va_loc = 0.0f, vb_loc = 0.0f, cov_loc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int p = lane + k * 32;
        if (p < P) {
            const float da = rv[k] - mean_a;
            const float db = nv[k] - mean_b;
            const float wn = w_loc[k];
            va_loc += wn * da * da;
            vb_loc += wn * db * db;
            cov_loc += wn * da * db;
        }
    }
    const float var_a = warpSum(va_loc);
    const float var_b = warpSum(vb_loc);
    const float cov = warpSum(cov_loc);

    if (lane == 0) {
        const float prod = var_a * var_b;
        float corr = 0.0f;
        if (prod > eps * eps) {
            corr = cov / sqrtf(prod);
            corr = fminf(fmaxf(corr, -1.0f), 1.0f);
        }
        bool valid = isfinite(corr) && (prod > eps * eps);
        if (ncc_min_var > 0.0f) {
            valid = valid && (var_a > ncc_min_var) && (var_b > ncc_min_var);
        }
        if (ncc_min_corr > 0.0f) {
            valid = valid && (ncc_square ? (fabsf(corr) > ncc_min_corr) : (corr > ncc_min_corr));
        }
        if (valid) {
            float resid = ncc_square ? fminf(fmaxf(1.0f - corr * corr, 0.0f), 1.0f) : (1.0f - corr);
            out_resid[idx] = w_geo[idx] * resid;
            out_valid[idx] = 1;
        } else {
            out_resid[idx] = 0.0f;
            out_valid[idx] = 0;
        }
    }
}

// 1-warp-per-patch backward kernel: 0 local-memory stack spills, full coalesced patch sampling.
template<int TP>
__global__ void fusedBilateralNCCBackwardKernel(
    const int Ns, const int* __restrict__ d_n_actual,
    const int P_in,
    const int center_idx,
    const int H_r, const int W_r,
    const int H_n, const int W_n,
    const float* __restrict__ gray_ref,
    const float* __restrict__ gray_nei,
    const float* __restrict__ uv_ref,
    const float* __restrict__ offsets,
    const float* __restrict__ K_ref_inv,
    const float* __restrict__ K_nei,
    const float* __restrict__ R_rel,
    const float* __restrict__ t_rel,
    const float* __restrict__ n_cam_ref,
    const float* __restrict__ d_plane,
    const float* __restrict__ w_geo,
    const uint8_t* __restrict__ valid_mask,
    const float* __restrict__ dL_dresid,
    const bool bilateral,
    const float sigma_color,
    const bool ncc_square,
    const float eps,
    float* __restrict__ dL_dn_cam_ref,
    float* __restrict__ dL_dd_plane)
{
    // Only a uniform block exit is safe before initSharedCamera's barriers.
    const int n_act = d_n_actual ? min(Ns, *d_n_actual) : Ns;
    if (static_cast<int>(blockIdx.x * WARPS_PER_BLOCK) >= n_act) return;
    const int P = (TP > 0) ? TP : P_in;
    __shared__ float s_off_u[MAX_PATCH_P];
    __shared__ float s_off_v[MAX_PATCH_P];
    __shared__ float s_Kr_inv[9];
    __shared__ float s_Kn[9];
    __shared__ float s_R[9];
    __shared__ float s_t[3];
    __shared__ float s_Hinf[9];
    __shared__ float s_epi[3];

    const int tid = threadIdx.x;
    initSharedCamera(tid, P, offsets, K_ref_inv, K_nei, R_rel, t_rel,
                     s_off_u, s_off_v, s_Kr_inv, s_Kn, s_R, s_t, s_Hinf, s_epi);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int idx = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (idx >= n_act) return;

    if (!valid_mask[idx]) return;
    const float g_out = dL_dresid[idx];
    if (g_out == 0.0f) return;

    const float u0 = uv_ref[2 * idx + 0];
    const float v0 = uv_ref[2 * idx + 1];
    const float nx = n_cam_ref[3 * idx + 0];
    const float ny = n_cam_ref[3 * idx + 1];
    const float nz = n_cam_ref[3 * idx + 2];
    const float dp = d_plane[idx];

    float H[9];
    computeHomographyFast(s_Hinf, s_epi, s_Kr_inv, nx, ny, nz, dp, eps, H);

    float rv[2] = {0.0f, 0.0f};
    float nv[2] = {0.0f, 0.0f};
    float du[2] = {0.0f, 0.0f};
    float dv[2] = {0.0f, 0.0f};
    float ur_a[2] = {0.0f, 0.0f};
    float vr_a[2] = {0.0f, 0.0f};
    float un_a[2] = {0.0f, 0.0f};
    float vn_a[2] = {0.0f, 0.0f};
    float inv_qz_a[2] = {0.0f, 0.0f};

    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int p = lane + k * 32;
        if (p < P) {
            const float ur = u0 + s_off_u[p];
            const float vr = v0 + s_off_v[p];
            const float qx = H[0] * ur + H[1] * vr + H[2];
            const float qy = H[3] * ur + H[4] * vr + H[5];
            const float qz = H[6] * ur + H[7] * vr + H[8];
            const float inv_qz = 1.0f / qz;
            const float un = qx * inv_qz;
            const float vn = qy * inv_qz;
            ur_a[k] = ur;
            vr_a[k] = vr;
            un_a[k] = un;
            vn_a[k] = vn;
            inv_qz_a[k] = inv_qz;
            rv[k] = sampleBilinearGray(gray_ref, H_r, W_r, ur, vr);
            sampleBilinearGrayWithGrad(gray_nei, H_n, W_n, un, vn, nv[k], du[k], dv[k]);
        }
    }

    const float ref_c_src = (center_idx < 32) ? rv[0] : rv[1];
    const float ref_c = __shfl_sync(0xffffffffu, ref_c_src, center_idx & 31);

    const bool use_bilat = bilateral && (sigma_color > 0.0f);
    const float inv_2sig2 = use_bilat ? (1.0f / (2.0f * sigma_color * sigma_color + 1e-12f)) : 0.0f;

    float w_loc[2] = {0.0f, 0.0f};
    float w_sum_loc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int p = lane + k * 32;
        if (p < P) {
            float wp = 1.0f;
            if (use_bilat) {
                float diff = rv[k] - ref_c;
                wp = expf(-diff * diff * inv_2sig2);
            }
            w_loc[k] = wp;
            w_sum_loc += wp;
        }
    }

    const float w_sum = warpSum(w_sum_loc);
    const bool fallback_unif = (w_sum <= eps);
    const float inv_wsum = fallback_unif ? (1.0f / static_cast<float>(P)) : (1.0f / w_sum);

    float ma_loc = 0.0f, mb_loc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int p = lane + k * 32;
        if (p < P) {
            float wn = fallback_unif ? inv_wsum : (w_loc[k] * inv_wsum);
            w_loc[k] = wn;
            ma_loc += wn * rv[k];
            mb_loc += wn * nv[k];
        }
    }
    const float mean_a = warpSum(ma_loc);
    const float mean_b = warpSum(mb_loc);

    float va_loc = 0.0f, vb_loc = 0.0f, cov_loc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int p = lane + k * 32;
        if (p < P) {
            const float da = rv[k] - mean_a;
            const float db = nv[k] - mean_b;
            const float wn = w_loc[k];
            va_loc += wn * da * da;
            vb_loc += wn * db * db;
            cov_loc += wn * da * db;
        }
    }
    const float var_a = warpSum(va_loc);
    const float var_b = warpSum(vb_loc);
    const float cov = warpSum(cov_loc);

    const float prod = var_a * var_b;
    if (!(prod > eps * eps) || !(var_b > eps)) return;
    const float denom = sqrtf(prod);
    const float corr_raw = cov / denom;
    const bool clamped = (corr_raw <= -1.0f) || (corr_raw >= 1.0f);
    const float corr = fminf(fmaxf(corr_raw, -1.0f), 1.0f);

    float dL_dcorr = 0.0f;
    if (!clamped) {
        if (ncc_square) {
            float r2 = 1.0f - corr * corr;
            if (r2 > 0.0f && r2 < 1.0f) {
                dL_dcorr = g_out * w_geo[idx] * (-2.0f * corr);
            }
        } else {
            dL_dcorr = g_out * w_geo[idx] * (-1.0f);
        }
    }
    if (dL_dcorr == 0.0f) return;

    const float inv_denom = 1.0f / denom;
    const float cov_over_varb = cov / var_b;

    float dH_loc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int p = lane + k * 32;
        if (p < P) {
            const float da = rv[k] - mean_a;
            const float db = nv[k] - mean_b;
            const float dL_db = dL_dcorr * w_loc[k] * (da - cov_over_varb * db) * inv_denom;
            const float dL_dun = dL_db * du[k];
            const float dL_dvn = dL_db * dv[k];

            const float inv_qz = inv_qz_a[k];
            const float dL_dqx = dL_dun * inv_qz;
            const float dL_dqy = dL_dvn * inv_qz;
            const float dL_dqz = -(dL_dun * un_a[k] + dL_dvn * vn_a[k]) * inv_qz;

            const float ur = ur_a[k];
            const float vr = vr_a[k];
            dH_loc[0] += dL_dqx * ur; dH_loc[1] += dL_dqx * vr; dH_loc[2] += dL_dqx;
            dH_loc[3] += dL_dqy * ur; dH_loc[4] += dL_dqy * vr; dH_loc[5] += dL_dqy;
            dH_loc[6] += dL_dqz * ur; dH_loc[7] += dL_dqz * vr; dH_loc[8] += dL_dqz;
        }
    }

    float dH[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        dH[i] = warpSum(dH_loc[i]);
    }

    if (lane == 0) {
        float M_tmp[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                M_tmp[r * 3 + c] = s_Kn[0 * 3 + r] * dH[0 * 3 + c]
                                 + s_Kn[1 * 3 + r] * dH[1 * 3 + c]
                                 + s_Kn[2 * 3 + r] * dH[2 * 3 + c];
            }
        }
        float dA[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                dA[r * 3 + c] = M_tmp[r * 3 + 0] * s_Kr_inv[c * 3 + 0]
                              + M_tmp[r * 3 + 1] * s_Kr_inv[c * 3 + 1]
                              + M_tmp[r * 3 + 2] * s_Kr_inv[c * 3 + 2];
            }
        }

        const bool d_ok = fabsf(dp) > eps;
        const float d_safe = d_ok ? dp : eps;
        const float inv_d = 1.0f / d_safe;

        const float g0 = s_t[0] * dA[0] + s_t[1] * dA[3] + s_t[2] * dA[6];
        const float g1 = s_t[0] * dA[1] + s_t[1] * dA[4] + s_t[2] * dA[7];
        const float g2 = s_t[0] * dA[2] + s_t[1] * dA[5] + s_t[2] * dA[8];

        dL_dn_cam_ref[3 * idx + 0] = g0 * inv_d;
        dL_dn_cam_ref[3 * idx + 1] = g1 * inv_d;
        dL_dn_cam_ref[3 * idx + 2] = g2 * inv_d;
        dL_dd_plane[idx] = d_ok ? (-(g0 * nx + g1 * ny + g2 * nz) * inv_d * inv_d) : 0.0f;
    }
}

const int* deviceCount(const c10::optional<torch::Tensor>& count, const torch::Tensor& uv)
{
    if (!count) return nullptr;
    TORCH_CHECK(count->device() == uv.device() && count->numel() == 1 &&
                count->scalar_type() == torch::kInt32,
                "n_actual_dev must be a single int32 on the patch device");
    return count->data_ptr<int>();
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor> FusedBilateralNCCForwardCUDA(
    const torch::Tensor& gray_ref,
    const torch::Tensor& gray_nei,
    const torch::Tensor& uv_ref,
    const torch::Tensor& offsets,
    const torch::Tensor& K_ref_inv,
    const torch::Tensor& K_nei,
    const torch::Tensor& R_rel,
    const torch::Tensor& t_rel,
    const torch::Tensor& n_cam_ref,
    const torch::Tensor& d_plane,
    const torch::Tensor& w_geo,
    const torch::Tensor& geo_ok,
    const int center_idx,
    const bool bilateral,
    const float sigma_color,
    const float ncc_min_corr,
    const float ncc_min_var,
    const bool ncc_square,
    const float eps,
    c10::optional<torch::Tensor> n_actual_dev)
{
    const c10::cuda::CUDAGuard guard(uv_ref.device());
    const int* count = deviceCount(n_actual_dev, uv_ref);
    const int Ns = static_cast<int>(uv_ref.size(0));
    const int P = static_cast<int>(offsets.size(0));
    TORCH_CHECK(gray_ref.is_cuda() && gray_nei.is_cuda() && uv_ref.is_cuda() && offsets.is_cuda() &&
                K_ref_inv.is_cuda() && K_nei.is_cuda() && R_rel.is_cuda() && t_rel.is_cuda() &&
                n_cam_ref.is_cuda() && d_plane.is_cuda() && w_geo.is_cuda() && geo_ok.is_cuda(),
                "fused_bilateral_ncc_forward requires CUDA tensors");
    TORCH_CHECK(P > 0 && P <= MAX_PATCH_P, "fused_bilateral_ncc supports 0 < P <= 64");
    TORCH_CHECK(center_idx >= 0 && center_idx < P, "center_idx out of range [0, P)");
    TORCH_CHECK(K_ref_inv.numel() == 9 && K_nei.numel() == 9 && R_rel.numel() == 9 && t_rel.numel() == 3,
                "invalid camera matrix sizes");
    TORCH_CHECK(n_cam_ref.size(0) == Ns && n_cam_ref.numel() == Ns * 3 &&
                d_plane.numel() == Ns && w_geo.numel() == Ns && geo_ok.numel() == Ns,
                "per-sample tensor size mismatch");
    const int H_r = static_cast<int>(gray_ref.size(-2));
    const int W_r = static_cast<int>(gray_ref.size(-1));
    const int H_n = static_cast<int>(gray_nei.size(-2));
    const int W_n = static_cast<int>(gray_nei.size(-1));
    TORCH_CHECK(H_r > 0 && W_r > 0 && H_n > 0 && W_n > 0, "empty image passed to fused_bilateral_ncc");

    auto opts_f = uv_ref.options().dtype(torch::kFloat32);
    auto out_resid = torch::empty({Ns}, opts_f);
    auto out_valid = torch::empty({Ns}, uv_ref.options().dtype(torch::kUInt8));

    if (count) {
        out_resid.zero_();
        out_valid.zero_();
    }
    if (Ns > 0) {
        const int blocks = (Ns + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        auto stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH_NCC_FWD(TP_VAL) \
        fusedBilateralNCCForwardKernel<TP_VAL><<<blocks, NCC_THREADS, 0, stream>>>( \
            Ns, count, P, center_idx, H_r, W_r, H_n, W_n, \
            gray_ref.contiguous().data_ptr<float>(), \
            gray_nei.contiguous().data_ptr<float>(), \
            uv_ref.contiguous().data_ptr<float>(), \
            offsets.contiguous().data_ptr<float>(), \
            K_ref_inv.contiguous().data_ptr<float>(), \
            K_nei.contiguous().data_ptr<float>(), \
            R_rel.contiguous().data_ptr<float>(), \
            t_rel.contiguous().data_ptr<float>(), \
            n_cam_ref.contiguous().data_ptr<float>(), \
            d_plane.contiguous().data_ptr<float>(), \
            w_geo.contiguous().data_ptr<float>(), \
            geo_ok.contiguous().data_ptr<bool>(), \
            bilateral, sigma_color, ncc_min_corr, ncc_min_var, ncc_square, eps, \
            out_resid.data_ptr<float>(), \
            out_valid.data_ptr<uint8_t>())
        if (P == 25)      LAUNCH_NCC_FWD(25);
        else if (P == 49) LAUNCH_NCC_FWD(49);
        else if (P == 9)  LAUNCH_NCC_FWD(9);
        else              LAUNCH_NCC_FWD(0);
#undef LAUNCH_NCC_FWD
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return std::make_tuple(out_resid, out_valid);
}

std::tuple<torch::Tensor, torch::Tensor> FusedBilateralNCCBackwardCUDA(
    const torch::Tensor& gray_ref,
    const torch::Tensor& gray_nei,
    const torch::Tensor& uv_ref,
    const torch::Tensor& offsets,
    const torch::Tensor& K_ref_inv,
    const torch::Tensor& K_nei,
    const torch::Tensor& R_rel,
    const torch::Tensor& t_rel,
    const torch::Tensor& n_cam_ref,
    const torch::Tensor& d_plane,
    const torch::Tensor& w_geo,
    const torch::Tensor& valid_mask,
    const torch::Tensor& dL_dresid,
    const int center_idx,
    const bool bilateral,
    const float sigma_color,
    const bool ncc_square,
    const float eps,
    c10::optional<torch::Tensor> n_actual_dev)
{
    const c10::cuda::CUDAGuard guard(uv_ref.device());
    const int* count = deviceCount(n_actual_dev, uv_ref);
    const int Ns = static_cast<int>(uv_ref.size(0));
    const int P = static_cast<int>(offsets.size(0));
    TORCH_CHECK(gray_ref.is_cuda() && gray_nei.is_cuda() && uv_ref.is_cuda() && offsets.is_cuda() &&
                K_ref_inv.is_cuda() && K_nei.is_cuda() && R_rel.is_cuda() && t_rel.is_cuda() &&
                n_cam_ref.is_cuda() && d_plane.is_cuda() && w_geo.is_cuda() &&
                valid_mask.is_cuda() && dL_dresid.is_cuda(),
                "fused_bilateral_ncc_backward requires CUDA tensors");
    TORCH_CHECK(P > 0 && P <= MAX_PATCH_P, "fused_bilateral_ncc supports 0 < P <= 64");
    TORCH_CHECK(center_idx >= 0 && center_idx < P, "center_idx out of range [0, P)");
    TORCH_CHECK(K_ref_inv.numel() == 9 && K_nei.numel() == 9 && R_rel.numel() == 9 && t_rel.numel() == 3,
                "invalid camera matrix sizes");
    const int H_r = static_cast<int>(gray_ref.size(-2));
    const int W_r = static_cast<int>(gray_ref.size(-1));
    const int H_n = static_cast<int>(gray_nei.size(-2));
    const int W_n = static_cast<int>(gray_nei.size(-1));
    TORCH_CHECK(H_r > 0 && W_r > 0 && H_n > 0 && W_n > 0, "empty image passed to fused_bilateral_ncc");

    auto opts_f = uv_ref.options().dtype(torch::kFloat32);
    auto dL_dn = torch::zeros({Ns, 3}, opts_f);
    auto dL_dd = torch::zeros({Ns}, opts_f);

    if (Ns > 0) {
        const int blocks = (Ns + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        auto stream = at::cuda::getCurrentCUDAStream();
#define LAUNCH_NCC_BWD(TP_VAL) \
        fusedBilateralNCCBackwardKernel<TP_VAL><<<blocks, NCC_THREADS, 0, stream>>>( \
            Ns, count, P, center_idx, H_r, W_r, H_n, W_n, \
            gray_ref.contiguous().data_ptr<float>(), \
            gray_nei.contiguous().data_ptr<float>(), \
            uv_ref.contiguous().data_ptr<float>(), \
            offsets.contiguous().data_ptr<float>(), \
            K_ref_inv.contiguous().data_ptr<float>(), \
            K_nei.contiguous().data_ptr<float>(), \
            R_rel.contiguous().data_ptr<float>(), \
            t_rel.contiguous().data_ptr<float>(), \
            n_cam_ref.contiguous().data_ptr<float>(), \
            d_plane.contiguous().data_ptr<float>(), \
            w_geo.contiguous().data_ptr<float>(), \
            valid_mask.contiguous().data_ptr<uint8_t>(), \
            dL_dresid.contiguous().data_ptr<float>(), \
            bilateral, sigma_color, ncc_square, eps, \
            dL_dn.data_ptr<float>(), \
            dL_dd.data_ptr<float>())
        if (P == 25)      LAUNCH_NCC_BWD(25);
        else if (P == 49) LAUNCH_NCC_BWD(49);
        else if (P == 9)  LAUNCH_NCC_BWD(9);
        else              LAUNCH_NCC_BWD(0);
#undef LAUNCH_NCC_BWD
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return std::make_tuple(dL_dn, dL_dd);
}
