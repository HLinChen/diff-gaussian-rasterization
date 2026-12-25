#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr int NCC_THREADS = 256;
constexpr int MAX_PATCH_P = 64;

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

__device__ __forceinline__ void computeHomography(
    const float* __restrict__ K_nei,     // [9]
    const float* __restrict__ K_ref_inv, // [9]
    const float* __restrict__ R_rel,     // [9]
    const float* __restrict__ t_rel,     // [3]
    float nx, float ny, float nz, float d_plane, float eps,
    float H[9])
{
    float d_safe = (fabsf(d_plane) > eps) ? d_plane : eps;
    float inv_d = 1.0f / d_safe;

    // A = R_rel + (t_rel * n^T) / d_safe
    float A[9];
    A[0] = R_rel[0] + t_rel[0] * nx * inv_d;
    A[1] = R_rel[1] + t_rel[0] * ny * inv_d;
    A[2] = R_rel[2] + t_rel[0] * nz * inv_d;
    A[3] = R_rel[3] + t_rel[1] * nx * inv_d;
    A[4] = R_rel[4] + t_rel[1] * ny * inv_d;
    A[5] = R_rel[5] + t_rel[1] * nz * inv_d;
    A[6] = R_rel[6] + t_rel[2] * nx * inv_d;
    A[7] = R_rel[7] + t_rel[2] * ny * inv_d;
    A[8] = R_rel[8] + t_rel[2] * nz * inv_d;

    // T = K_nei @ A
    float T[9];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            T[r * 3 + c] = K_nei[r * 3 + 0] * A[0 * 3 + c]
                         + K_nei[r * 3 + 1] * A[1 * 3 + c]
                         + K_nei[r * 3 + 2] * A[2 * 3 + c];
        }
    }
    // H = T @ K_ref_inv
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            H[r * 3 + c] = T[r * 3 + 0] * K_ref_inv[0 * 3 + c]
                         + T[r * 3 + 1] * K_ref_inv[1 * 3 + c]
                         + T[r * 3 + 2] * K_ref_inv[2 * 3 + c];
        }
    }
}

template<int TP>
__global__ void fusedBilateralNCCForwardKernel(
    const int Ns,
    const int P_in,
    const int center_idx,
    const int H_r, const int W_r,
    const int H_n, const int W_n,
    const float* __restrict__ gray_ref,   // [H_r, W_r]
    const float* __restrict__ gray_nei,   // [H_n, W_n]
    const float* __restrict__ uv_ref,     // [Ns, 2]
    const float* __restrict__ offsets,    // [P, 2]
    const float* __restrict__ K_ref_inv,  // [9]
    const float* __restrict__ K_nei,      // [9]
    const float* __restrict__ R_rel,      // [9]
    const float* __restrict__ t_rel,      // [3]
    const float* __restrict__ n_cam_ref,  // [Ns, 3]
    const float* __restrict__ d_plane,    // [Ns]
    const float* __restrict__ w_geo,      // [Ns]
    const bool* __restrict__ geo_ok,      // [Ns]
    const bool bilateral,
    const float sigma_color,
    const float ncc_min_corr,
    const float ncc_min_var,
    const bool ncc_square,
    const float eps,
    float* __restrict__ out_resid,        // [Ns]
    uint8_t* __restrict__ out_valid)      // [Ns]
{
    const int P = (TP > 0) ? TP : P_in;
    constexpr int ARR_P = (TP > 0) ? TP : MAX_PATCH_P;
    __shared__ float s_off_u[MAX_PATCH_P];
    __shared__ float s_off_v[MAX_PATCH_P];
    __shared__ float s_Kr_inv[9];
    __shared__ float s_Kn[9];
    __shared__ float s_R[9];
    __shared__ float s_t[3];

    const int tid = threadIdx.x;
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

    const int idx = blockIdx.x * blockDim.x + tid;
    if (idx >= Ns) return;

    if (!geo_ok[idx]) {
        out_resid[idx] = 0.0f;
        out_valid[idx] = 0;
        return;
    }

    const float u0 = uv_ref[2 * idx + 0];
    const float v0 = uv_ref[2 * idx + 1];
    const float nx = n_cam_ref[3 * idx + 0];
    const float ny = n_cam_ref[3 * idx + 1];
    const float nz = n_cam_ref[3 * idx + 2];
    const float dp = d_plane[idx];

    float H[9];
    computeHomography(s_Kn, s_Kr_inv, s_R, s_t, nx, ny, nz, dp, eps, H);

    float ref_vals[ARR_P];
    float nei_vals[ARR_P];

    bool ok = true;
    for (int p = 0; p < P; ++p) {
        float ur = u0 + s_off_u[p];
        float vr = v0 + s_off_v[p];
        if (ur < 0.5f || ur > static_cast<float>(W_r) - 0.5f ||
            vr < 0.5f || vr > static_cast<float>(H_r) - 0.5f) {
            ok = false;
            break;
        }
        float qx = H[0] * ur + H[1] * vr + H[2];
        float qy = H[3] * ur + H[4] * vr + H[5];
        float qz = H[6] * ur + H[7] * vr + H[8];
        if (fabsf(qz) <= eps) {
            ok = false;
            break;
        }
        float un = qx / qz;
        float vn = qy / qz;
        if (un < 0.5f || un > static_cast<float>(W_n) - 0.5f ||
            vn < 0.5f || vn > static_cast<float>(H_n) - 0.5f) {
            ok = false;
            break;
        }
        float rv = sampleBilinearGray(gray_ref, H_r, W_r, ur, vr);
        float nv = sampleBilinearGray(gray_nei, H_n, W_n, un, vn);
        if (!isfinite(nv)) {
            ok = false;
            break;
        }
        ref_vals[p] = rv;
        nei_vals[p] = nv;
    }

    if (!ok) {
        out_resid[idx] = 0.0f;
        out_valid[idx] = 0;
        return;
    }

    // Bilateral weights (from detached reference grayscale)
    float w_arr[ARR_P];
    float w_sum = 0.0f;
    const bool use_bilat = bilateral && (sigma_color > 0.0f);
    const float inv_2sig2 = use_bilat ? (1.0f / (2.0f * sigma_color * sigma_color + 1e-12f)) : 0.0f;
    const float ref_c = ref_vals[center_idx];
    for (int p = 0; p < P; ++p) {
        float wp = 1.0f;
        if (use_bilat) {
            float diff = ref_vals[p] - ref_c;
            wp = expf(-diff * diff * inv_2sig2);
        }
        w_arr[p] = wp;
        w_sum += wp;
    }
    const float inv_wsum = (w_sum > eps) ? (1.0f / w_sum) : (1.0f / static_cast<float>(P));
    const bool fallback_unif = (w_sum <= eps);

    float mean_a = 0.0f, mean_b = 0.0f;
    for (int p = 0; p < P; ++p) {
        float wn = fallback_unif ? inv_wsum : (w_arr[p] * inv_wsum);
        w_arr[p] = wn;
        mean_a += wn * ref_vals[p];
        mean_b += wn * nei_vals[p];
    }

    float var_a = 0.0f, var_b = 0.0f, cov = 0.0f;
    for (int p = 0; p < P; ++p) {
        float da = ref_vals[p] - mean_a;
        float db = nei_vals[p] - mean_b;
        float wn = w_arr[p];
        var_a += wn * da * da;
        var_b += wn * db * db;
        cov += wn * da * db;
    }

    float prod = var_a * var_b;
    float corr = 0.0f;
    if (prod > eps * eps) {
        corr = cov / sqrtf(prod);
        corr = fminf(fmaxf(corr, -1.0f), 1.0f);
    }

    if (ncc_min_corr > 0.0f || ncc_min_var > 0.0f) {
        float cg = ncc_square ? fabsf(corr) : corr;
        if (!(cg > ncc_min_corr && var_a > ncc_min_var && var_b > ncc_min_var)) {
            out_resid[idx] = 0.0f;
            out_valid[idx] = 0;
            return;
        }
    }

    float resid_val = ncc_square
        ? (w_geo[idx] * fminf(fmaxf(1.0f - corr * corr, 0.0f), 1.0f))
        : (w_geo[idx] * (1.0f - corr));
    if (!isfinite(resid_val)) {
        out_resid[idx] = 0.0f;
        out_valid[idx] = 0;
        return;
    }
    out_resid[idx] = resid_val;
    out_valid[idx] = 1;
}

template<int TP>
__global__ void fusedBilateralNCCBackwardKernel(
    const int Ns,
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
    const float* __restrict__ dL_dresid,  // [Ns]
    const bool bilateral,
    const float sigma_color,
    const bool ncc_square,
    const float eps,
    float* __restrict__ dL_dn_cam_ref,    // [Ns, 3]
    float* __restrict__ dL_dd_plane)      // [Ns]
{
    const int P = (TP > 0) ? TP : P_in;
    constexpr int ARR_P = (TP > 0) ? TP : MAX_PATCH_P;
    __shared__ float s_off_u[MAX_PATCH_P];
    __shared__ float s_off_v[MAX_PATCH_P];
    __shared__ float s_Kr_inv[9];
    __shared__ float s_Kn[9];
    __shared__ float s_R[9];
    __shared__ float s_t[3];

    const int tid = threadIdx.x;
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

    const int idx = blockIdx.x * blockDim.x + tid;
    if (idx >= Ns) return;

    if (valid_mask[idx] == 0) {
        dL_dn_cam_ref[3 * idx + 0] = 0.0f;
        dL_dn_cam_ref[3 * idx + 1] = 0.0f;
        dL_dn_cam_ref[3 * idx + 2] = 0.0f;
        dL_dd_plane[idx] = 0.0f;
        return;
    }

    const float g_out = dL_dresid[idx];
    if (g_out == 0.0f || !isfinite(g_out)) {
        dL_dn_cam_ref[3 * idx + 0] = 0.0f;
        dL_dn_cam_ref[3 * idx + 1] = 0.0f;
        dL_dn_cam_ref[3 * idx + 2] = 0.0f;
        dL_dd_plane[idx] = 0.0f;
        return;
    }

    const float u0 = uv_ref[2 * idx + 0];
    const float v0 = uv_ref[2 * idx + 1];
    const float nx = n_cam_ref[3 * idx + 0];
    const float ny = n_cam_ref[3 * idx + 1];
    const float nz = n_cam_ref[3 * idx + 2];
    const float dp = d_plane[idx];

    float H[9];
    computeHomography(s_Kn, s_Kr_inv, s_R, s_t, nx, ny, nz, dp, eps, H);

    // Recompute qz/un/vn in the second pass instead of storing 3 extra arrays (-768 B/thread).
    float ref_vals[ARR_P];
    float nei_vals[ARR_P];
    float dI_du[ARR_P];
    float dI_dv[ARR_P];

    for (int p = 0; p < P; ++p) {
        float ur = u0 + s_off_u[p];
        float vr = v0 + s_off_v[p];
        float qx = H[0] * ur + H[1] * vr + H[2];
        float qy = H[3] * ur + H[4] * vr + H[5];
        float qz = H[6] * ur + H[7] * vr + H[8];
        float inv_qz = 1.0f / qz;
        float un = qx / qz;
        float vn = qy / qz;
        ref_vals[p] = sampleBilinearGray(gray_ref, H_r, W_r, ur, vr);
        sampleBilinearGrayWithGrad(gray_nei, H_n, W_n, un, vn, nei_vals[p], dI_du[p], dI_dv[p]);
    }

    float w_arr[ARR_P];
    float w_sum = 0.0f;
    const bool use_bilat = bilateral && (sigma_color > 0.0f);
    const float inv_2sig2 = use_bilat ? (1.0f / (2.0f * sigma_color * sigma_color + 1e-12f)) : 0.0f;
    const float ref_c = ref_vals[center_idx];
    for (int p = 0; p < P; ++p) {
        float wp = 1.0f;
        if (use_bilat) {
            float diff = ref_vals[p] - ref_c;
            wp = expf(-diff * diff * inv_2sig2);
        }
        w_arr[p] = wp;
        w_sum += wp;
    }
    const float inv_wsum = (w_sum > eps) ? (1.0f / w_sum) : (1.0f / static_cast<float>(P));
    const bool fallback_unif = (w_sum <= eps);

    float mean_a = 0.0f, mean_b = 0.0f;
    for (int p = 0; p < P; ++p) {
        float wn = fallback_unif ? inv_wsum : (w_arr[p] * inv_wsum);
        w_arr[p] = wn;
        mean_a += wn * ref_vals[p];
        mean_b += wn * nei_vals[p];
    }

    float var_a = 0.0f, var_b = 0.0f, cov = 0.0f;
    for (int p = 0; p < P; ++p) {
        float da = ref_vals[p] - mean_a;
        float db = nei_vals[p] - mean_b;
        float wn = w_arr[p];
        var_a += wn * da * da;
        var_b += wn * db * db;
        cov += wn * da * db;
    }

    float prod = var_a * var_b;
    if (prod <= eps * eps) {
        dL_dn_cam_ref[3 * idx + 0] = 0.0f;
        dL_dn_cam_ref[3 * idx + 1] = 0.0f;
        dL_dn_cam_ref[3 * idx + 2] = 0.0f;
        dL_dd_plane[idx] = 0.0f;
        return;
    }
    float denom = sqrtf(prod);
    float corr_raw = cov / denom;
    bool clamped = (corr_raw < -1.0f) || (corr_raw > 1.0f);
    float corr = fminf(fmaxf(corr_raw, -1.0f), 1.0f);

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

    // d(corr)/d(b_p) = w_p * (da_p - (cov / var_b) * db_p) / sqrt(var_a * var_b)
    // (Notice mean_b derivative cancels identically because sum_p w_p * da_p = 0 and sum_p w_p * db_p = 0!)
    const float inv_denom = 1.0f / denom;
    const float cov_over_varb = cov / var_b;

    // Accumulate dL/dH [3x3]
    float dH[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = 0; p < P; ++p) {
        float da = ref_vals[p] - mean_a;
        float db = nei_vals[p] - mean_b;
        float dL_db = dL_dcorr * w_arr[p] * (da - cov_over_varb * db) * inv_denom;
        float dL_dun = dL_db * dI_du[p];
        float dL_dvn = dL_db * dI_dv[p];

        float ur = u0 + s_off_u[p];
        float vr = v0 + s_off_v[p];
        float qx = H[0] * ur + H[1] * vr + H[2];
        float qy = H[3] * ur + H[4] * vr + H[5];
        float qz = H[6] * ur + H[7] * vr + H[8];
        float inv_qz = 1.0f / qz;
        float un = qx / qz;
        float vn = qy / qz;

        float dL_dqx = dL_dun * inv_qz;
        float dL_dqy = dL_dvn * inv_qz;
        float dL_dqz = -(dL_dun * un + dL_dvn * vn) * inv_qz;

        dH[0] += dL_dqx * ur; dH[1] += dL_dqx * vr; dH[2] += dL_dqx;
        dH[3] += dL_dqy * ur; dH[4] += dL_dqy * vr; dH[5] += dL_dqy;
        dH[6] += dL_dqz * ur; dH[7] += dL_dqz * vr; dH[8] += dL_dqz;
    }

    // H = K_nei @ A @ K_ref_inv  =>  dA = K_nei^T @ dH @ K_ref_inv^T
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

    // A = R_rel + (t_rel * n^T) / d_safe
    const bool d_ok = fabsf(dp) > eps;
    const float d_safe = d_ok ? dp : eps;
    const float inv_d = 1.0f / d_safe;

    // g_vec[c] = sum_r t_rel[r] * dA[r, c]
    float g0 = s_t[0] * dA[0] + s_t[1] * dA[3] + s_t[2] * dA[6];
    float g1 = s_t[0] * dA[1] + s_t[1] * dA[4] + s_t[2] * dA[7];
    float g2 = s_t[0] * dA[2] + s_t[1] * dA[5] + s_t[2] * dA[8];

    dL_dn_cam_ref[3 * idx + 0] = g0 * inv_d;
    dL_dn_cam_ref[3 * idx + 1] = g1 * inv_d;
    dL_dn_cam_ref[3 * idx + 2] = g2 * inv_d;
    dL_dd_plane[idx] = d_ok ? (-(g0 * nx + g1 * ny + g2 * nz) * inv_d * inv_d) : 0.0f;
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
    const float eps)
{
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
    auto out_resid = torch::zeros({Ns}, opts_f);
    auto out_valid = torch::zeros({Ns}, uv_ref.options().dtype(torch::kUInt8));

    if (Ns > 0) {
        const int blocks = (Ns + NCC_THREADS - 1) / NCC_THREADS;
#define LAUNCH_NCC_FWD(TP_VAL) \
        fusedBilateralNCCForwardKernel<TP_VAL><<<blocks, NCC_THREADS>>>( \
            Ns, P, center_idx, H_r, W_r, H_n, W_n, \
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
    const float eps)
{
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
        const int blocks = (Ns + NCC_THREADS - 1) / NCC_THREADS;
#define LAUNCH_NCC_BWD(TP_VAL) \
        fusedBilateralNCCBackwardKernel<TP_VAL><<<blocks, NCC_THREADS>>>( \
            Ns, P, center_idx, H_r, W_r, H_n, W_n, \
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
    }
    return std::make_tuple(dL_dn, dL_dd);
}
