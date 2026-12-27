/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include "backward.h"
#include "auxiliary.h"
#include "config.h"
#include "ray_plane.h"
#include "warp_bitmap.h"
#include <cstdlib>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// Backward pass for conversion of spherical harmonics to RGB for
// each Gaussian.
__device__ void computeColorFromSH(
	int idx, int deg, int max_coeffs,
	const glm::vec3* means, glm::vec3 campos,
	const float* shs, const float* sh_dc, const float* sh_rest, int M_rest,
	const bool* clamped, const glm::vec3* dL_dcolor, glm::vec3* dL_dmeans,
	glm::vec3* dL_dshs, glm::vec3* dL_dsh_dc, glm::vec3* dL_dsh_rest)
{
	// Compute intermediate values, as it is done during forward
	glm::vec3 pos = means[idx];
	glm::vec3 dir_orig = pos - campos;
	glm::vec3 dir = dir_orig / glm::length(dir_orig);

	const bool split = (sh_dc != nullptr);
	const glm::vec3* sh_all = split ? nullptr : (((const glm::vec3*)shs) + idx * max_coeffs);
	const glm::vec3* sh_r = split ? (((const glm::vec3*)sh_rest) + idx * M_rest) : (sh_all + 1);

	// Use PyTorch rule for clamping: if clamping was applied,
	// gradient becomes 0.
	glm::vec3 dL_dRGB = dL_dcolor[idx];
	dL_dRGB.x *= clamped[3 * idx + 0] ? 0 : 1;
	dL_dRGB.y *= clamped[3 * idx + 1] ? 0 : 1;
	dL_dRGB.z *= clamped[3 * idx + 2] ? 0 : 1;

	glm::vec3 dRGBdx(0, 0, 0);
	glm::vec3 dRGBdy(0, 0, 0);
	glm::vec3 dRGBdz(0, 0, 0);
	float x = dir.x;
	float y = dir.y;
	float z = dir.z;

	// Target location for this Gaussian to write SH gradients to
	glm::vec3* dL_dsh0 = split ? (dL_dsh_dc + idx) : (dL_dshs + idx * max_coeffs);
	glm::vec3* dL_dshr = split ? (dL_dsh_rest + idx * M_rest) : (dL_dshs + idx * max_coeffs + 1);

	// No tricks here, just high school-level calculus.
	float dRGBdsh0 = SH_C0;
	*dL_dsh0 = dRGBdsh0 * dL_dRGB;
	if (deg > 0)
	{
		float dRGBdsh1 = -SH_C1 * y;
		float dRGBdsh2 = SH_C1 * z;
		float dRGBdsh3 = -SH_C1 * x;
		dL_dshr[0] = dRGBdsh1 * dL_dRGB;
		dL_dshr[1] = dRGBdsh2 * dL_dRGB;
		dL_dshr[2] = dRGBdsh3 * dL_dRGB;

		dRGBdx = -SH_C1 * sh_r[2];
		dRGBdy = -SH_C1 * sh_r[0];
		dRGBdz = SH_C1 * sh_r[1];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;

			float dRGBdsh4 = SH_C2[0] * xy;
			float dRGBdsh5 = SH_C2[1] * yz;
			float dRGBdsh6 = SH_C2[2] * (2.f * zz - xx - yy);
			float dRGBdsh7 = SH_C2[3] * xz;
			float dRGBdsh8 = SH_C2[4] * (xx - yy);
			dL_dshr[3] = dRGBdsh4 * dL_dRGB;
			dL_dshr[4] = dRGBdsh5 * dL_dRGB;
			dL_dshr[5] = dRGBdsh6 * dL_dRGB;
			dL_dshr[6] = dRGBdsh7 * dL_dRGB;
			dL_dshr[7] = dRGBdsh8 * dL_dRGB;

			dRGBdx += SH_C2[0] * y * sh_r[3] + SH_C2[2] * 2.f * -x * sh_r[5] + SH_C2[3] * z * sh_r[6] + SH_C2[4] * 2.f * x * sh_r[7];
			dRGBdy += SH_C2[0] * x * sh_r[3] + SH_C2[1] * z * sh_r[4] + SH_C2[2] * 2.f * -y * sh_r[5] + SH_C2[4] * 2.f * -y * sh_r[7];
			dRGBdz += SH_C2[1] * y * sh_r[4] + SH_C2[2] * 2.f * 2.f * z * sh_r[5] + SH_C2[3] * x * sh_r[6];

			if (deg > 2)
			{
				float dRGBdsh9 = SH_C3[0] * y * (3.f * xx - yy);
				float dRGBdsh10 = SH_C3[1] * xy * z;
				float dRGBdsh11 = SH_C3[2] * y * (4.f * zz - xx - yy);
				float dRGBdsh12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
				float dRGBdsh13 = SH_C3[4] * x * (4.f * zz - xx - yy);
				float dRGBdsh14 = SH_C3[5] * z * (xx - yy);
				float dRGBdsh15 = SH_C3[6] * x * (xx - 3.f * yy);
				dL_dshr[8] = dRGBdsh9 * dL_dRGB;
				dL_dshr[9] = dRGBdsh10 * dL_dRGB;
				dL_dshr[10] = dRGBdsh11 * dL_dRGB;
				dL_dshr[11] = dRGBdsh12 * dL_dRGB;
				dL_dshr[12] = dRGBdsh13 * dL_dRGB;
				dL_dshr[13] = dRGBdsh14 * dL_dRGB;
				dL_dshr[14] = dRGBdsh15 * dL_dRGB;

				dRGBdx += (
					SH_C3[0] * sh_r[8] * 3.f * 2.f * xy +
					SH_C3[1] * sh_r[9] * yz +
					SH_C3[2] * sh_r[10] * -2.f * xy +
					SH_C3[3] * sh_r[11] * -3.f * 2.f * xz +
					SH_C3[4] * sh_r[12] * (-3.f * xx + 4.f * zz - yy) +
					SH_C3[5] * sh_r[13] * 2.f * xz +
					SH_C3[6] * sh_r[14] * 3.f * (xx - yy));

				dRGBdy += (
					SH_C3[0] * sh_r[8] * 3.f * (xx - yy) +
					SH_C3[1] * sh_r[9] * xz +
					SH_C3[2] * sh_r[10] * (-3.f * yy + 4.f * zz - xx) +
					SH_C3[3] * sh_r[11] * -3.f * 2.f * yz +
					SH_C3[4] * sh_r[12] * -2.f * xy +
					SH_C3[5] * sh_r[13] * -2.f * yz +
					SH_C3[6] * sh_r[14] * -3.f * 2.f * xy);

				dRGBdz += (
					SH_C3[1] * sh_r[9] * xy +
					SH_C3[2] * sh_r[10] * 4.f * 2.f * yz +
					SH_C3[3] * sh_r[11] * 3.f * (2.f * zz - xx - yy) +
					SH_C3[4] * sh_r[12] * 4.f * 2.f * xz +
					SH_C3[5] * sh_r[13] * (xx - yy));
			}
		}
	}

	// The view direction is an input to the computation. View direction
	// is influenced by the Gaussian's mean, so SHs gradients
	// must propagate back into 3D position.
	glm::vec3 dL_ddir(glm::dot(dRGBdx, dL_dRGB), glm::dot(dRGBdy, dL_dRGB), glm::dot(dRGBdz, dL_dRGB));

	// Account for normalization of direction
	float3 dL_dmean = dnormvdv(float3{ dir_orig.x, dir_orig.y, dir_orig.z }, float3{ dL_ddir.x, dL_ddir.y, dL_ddir.z });

	// Gradients of loss w.r.t. Gaussian means, but only the portion 
	// that is caused because the mean affects the view-dependent color.
	// Additional mean gradient is accumulated in below methods.
	dL_dmeans[idx] += glm::vec3(dL_dmean.x, dL_dmean.y, dL_dmean.z);
}

// Backward version of INVERSE 2D covariance matrix computation
// (due to length launched as separate kernel before other 
// backward steps contained in preprocess)
__device__ __forceinline__ void computeCov2DDevice(int idx,
	const float3* means,
	const float* cov3Ds,
	const float h_x, float h_y,
	const float tan_fovx, float tan_fovy,
	const float kernel_size,
	const float4* conic_opacity,
	const float* coefs,
	const float* view_matrix,
	const float* dL_dconics,
	glm::vec3& dL_dmean_out,
	float dL_dcov_out[6])
{
	// Reading location of 3D covariance for this Gaussian
	const float* cov3D = cov3Ds + 6 * idx;

	// Fetch gradients, recompute 2D covariance and relevant 
	// intermediate forward results needed in the backward.
	float3 mean = means[idx];
	float3 dL_dconic = { dL_dconics[4 * idx], dL_dconics[4 * idx + 1], dL_dconics[4 * idx + 3] };
	float3 t = transformPoint4x3(mean, view_matrix);
	
	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	const float txtz = t.x / t.z;
	const float tytz = t.y / t.z;
	t.x = min(limx, max(-limx, txtz)) * t.z;
	t.y = min(limy, max(-limy, tytz)) * t.z;
	
	const float x_grad_mul = txtz < -limx || txtz > limx ? 0 : 1;
	const float y_grad_mul = tytz < -limy || tytz > limy ? 0 : 1;

	glm::mat3 J = glm::mat3(h_x / t.z, 0.0f, -(h_x * t.x) / (t.z * t.z),
		0.0f, h_y / t.z, -(h_y * t.y) / (t.z * t.z),
		0, 0, 0);

	glm::mat3 W = glm::mat3(
		view_matrix[0], view_matrix[4], view_matrix[8],
		view_matrix[1], view_matrix[5], view_matrix[9],
		view_matrix[2], view_matrix[6], view_matrix[10]);

	glm::mat3 Vrk = glm::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	glm::mat3 T = W * J;

	glm::mat3 cov2D = glm::transpose(T) * glm::transpose(Vrk) * T;

	// Use helper variables for 2D covariance entries. More compact.
	// The raw (undilated) entries are kept around for the Mip-Splatting
	// opacity-compensation gradient below.
	const float cov00 = cov2D[0][0];
	const float cov01 = cov2D[0][1];
	const float cov11 = cov2D[1][1];
	// kernel_size == 0 -> legacy 3DGS +0.3 low-pass filter (bitwise identical).
	const float ks = (kernel_size > 0.0f) ? kernel_size : 0.3f;
	float a = cov00 + ks;
	float b = cov01;
	float c = cov11 + ks;

	float denom = a * c - b * b;
	float dL_da = 0, dL_db = 0, dL_dc = 0;
	float denom2inv = 1.0f / ((denom * denom) + 0.0000001f);

	if (denom2inv != 0)
	{
		// Gradients of loss w.r.t. entries of 2D covariance matrix,
		// given gradients of loss w.r.t. conic matrix (inverse covariance matrix).
		// e.g., dL / da = dL / d_conic_a * d_conic_a / d_a
		dL_da = denom2inv * (-c * c * dL_dconic.x + 2 * b * c * dL_dconic.y + (denom - a * c) * dL_dconic.z);
		dL_dc = denom2inv * (-a * a * dL_dconic.z + 2 * a * b * dL_dconic.y + (denom - a * c) * dL_dconic.x);
		dL_db = denom2inv * 2 * (b * c * dL_dconic.x - (denom + 2 * b * b) * dL_dconic.y + a * b * dL_dconic.z);

		if (kernel_size > 0.0f)
		{
			// Mip-Splatting opacity compensation:
			//   coef = sqrt(det(Sigma) / det(Sigma + k*I)),  alpha_scale = coef
			// dL_dconics[4*idx + 2] holds sum_pixels(G * dL_dalpha), i.e. the
			// gradient w.r.t. conic_opacity.w == opacity * coef (accumulated by
			// BACKWARD::render only when kernel_size > 0).
			const float coef = coefs[idx];
			const float dL_dconic_w = dL_dconics[4 * idx + 2];
			// conic_opacity.w == opacity * coef  =>  recover the raw opacity.
			const float opacity = conic_opacity[idx].w / fmaxf(coef, 1e-12f);
			const float det_0 = fmaxf(1e-6f, cov00 * cov11 - cov01 * cov01);
			const float det_1 = fmaxf(1e-6f, a * c - b * b);
			const float dL_dcoef = dL_dconic_w * opacity;
			const float dL_dsqrtcoef = dL_dcoef * 0.5f / (coef + 1e-6f);
			const float dL_ddet0 = dL_dsqrtcoef / det_1;
			const float dL_ddet1 = -dL_ddet0 * coef;
			dL_da += dL_ddet0 * cov11 + dL_ddet1 * c;
			dL_db += (-2.0f * cov01) * (dL_ddet0 + dL_ddet1);
			dL_dc += dL_ddet0 * cov00 + dL_ddet1 * a;
		}

		// Gradients of loss L w.r.t. each 3D covariance matrix (Vrk) entry,
		// given gradients w.r.t. 2D covariance matrix (diagonal).
		// cov2D = transpose(T) * transpose(Vrk) * T;
		dL_dcov_out[0] = (T[0][0] * T[0][0] * dL_da + T[0][0] * T[1][0] * dL_db + T[1][0] * T[1][0] * dL_dc);
		dL_dcov_out[3] = (T[0][1] * T[0][1] * dL_da + T[0][1] * T[1][1] * dL_db + T[1][1] * T[1][1] * dL_dc);
		dL_dcov_out[5] = (T[0][2] * T[0][2] * dL_da + T[0][2] * T[1][2] * dL_db + T[1][2] * T[1][2] * dL_dc);

		// Gradients of loss L w.r.t. each 3D covariance matrix (Vrk) entry, 
		// given gradients w.r.t. 2D covariance matrix (off-diagonal).
		// Off-diagonal elements appear twice --> double the gradient.
		// cov2D = transpose(T) * transpose(Vrk) * T;
		dL_dcov_out[1] = 2 * T[0][0] * T[0][1] * dL_da + (T[0][0] * T[1][1] + T[0][1] * T[1][0]) * dL_db + 2 * T[1][0] * T[1][1] * dL_dc;
		dL_dcov_out[2] = 2 * T[0][0] * T[0][2] * dL_da + (T[0][0] * T[1][2] + T[0][2] * T[1][0]) * dL_db + 2 * T[1][0] * T[1][2] * dL_dc;
		dL_dcov_out[4] = 2 * T[0][2] * T[0][1] * dL_da + (T[0][1] * T[1][2] + T[0][2] * T[1][1]) * dL_db + 2 * T[1][1] * T[1][2] * dL_dc;
	}
	else
	{
		for (int i = 0; i < 6; i++)
			dL_dcov_out[i] = 0.0f;
	}

	// Gradients of loss w.r.t. upper 2x3 portion of intermediate matrix T
	// cov2D = transpose(T) * transpose(Vrk) * T;
	float dL_dT00 = 2 * (T[0][0] * Vrk[0][0] + T[0][1] * Vrk[0][1] + T[0][2] * Vrk[0][2]) * dL_da +
		(T[1][0] * Vrk[0][0] + T[1][1] * Vrk[0][1] + T[1][2] * Vrk[0][2]) * dL_db;
	float dL_dT01 = 2 * (T[0][0] * Vrk[1][0] + T[0][1] * Vrk[1][1] + T[0][2] * Vrk[1][2]) * dL_da +
		(T[1][0] * Vrk[1][0] + T[1][1] * Vrk[1][1] + T[1][2] * Vrk[1][2]) * dL_db;
	float dL_dT02 = 2 * (T[0][0] * Vrk[2][0] + T[0][1] * Vrk[2][1] + T[0][2] * Vrk[2][2]) * dL_da +
		(T[1][0] * Vrk[2][0] + T[1][1] * Vrk[2][1] + T[1][2] * Vrk[2][2]) * dL_db;
	float dL_dT10 = 2 * (T[1][0] * Vrk[0][0] + T[1][1] * Vrk[0][1] + T[1][2] * Vrk[0][2]) * dL_dc +
		(T[0][0] * Vrk[0][0] + T[0][1] * Vrk[0][1] + T[0][2] * Vrk[0][2]) * dL_db;
	float dL_dT11 = 2 * (T[1][0] * Vrk[1][0] + T[1][1] * Vrk[1][1] + T[1][2] * Vrk[1][2]) * dL_dc +
		(T[0][0] * Vrk[1][0] + T[0][1] * Vrk[1][1] + T[0][2] * Vrk[1][2]) * dL_db;
	float dL_dT12 = 2 * (T[1][0] * Vrk[2][0] + T[1][1] * Vrk[2][1] + T[1][2] * Vrk[2][2]) * dL_dc +
		(T[0][0] * Vrk[2][0] + T[0][1] * Vrk[2][1] + T[0][2] * Vrk[2][2]) * dL_db;

	// Gradients of loss w.r.t. upper 3x2 non-zero entries of Jacobian matrix
	// T = W * J
	float dL_dJ00 = W[0][0] * dL_dT00 + W[0][1] * dL_dT01 + W[0][2] * dL_dT02;
	float dL_dJ02 = W[2][0] * dL_dT00 + W[2][1] * dL_dT01 + W[2][2] * dL_dT02;
	float dL_dJ11 = W[1][0] * dL_dT10 + W[1][1] * dL_dT11 + W[1][2] * dL_dT12;
	float dL_dJ12 = W[2][0] * dL_dT10 + W[2][1] * dL_dT11 + W[2][2] * dL_dT12;

	float tz = 1.f / t.z;
	float tz2 = tz * tz;
	float tz3 = tz2 * tz;

	// Gradients of loss w.r.t. transformed Gaussian mean t
	float dL_dtx = x_grad_mul * -h_x * tz2 * dL_dJ02;
	float dL_dty = y_grad_mul * -h_y * tz2 * dL_dJ12;
	float dL_dtz = -h_x * tz2 * dL_dJ00 - h_y * tz2 * dL_dJ11 + (2 * h_x * t.x) * tz3 * dL_dJ02 + (2 * h_y * t.y) * tz3 * dL_dJ12;

	// Account for transformation of mean to t
	// t = transformPoint4x3(mean, view_matrix);
	float3 dL_dmean = transformVec4x3Transpose({ dL_dtx, dL_dty, dL_dtz }, view_matrix);

	// Gradients of loss w.r.t. Gaussian means, but only the portion 
	// that is caused because the mean affects the covariance matrix.
	// Additional mean gradient is accumulated in BACKWARD::preprocess.
	dL_dmean_out = glm::vec3(dL_dmean.x, dL_dmean.y, dL_dmean.z);
}

// ---------------------------------------------------------------------------
// Backward of the GGGS ray parameterisation  ray_plane = { px, py, tc, rsigma }
// Fused device helper: accumulates directly into register-resident
// dL_dmean_acc and dL_dcov_acc[6], eliminating global dL_dcov3D traffic.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void computeRayPlaneBackwardDevice(int idx,
	const float3* means,
	const float* cov3Ds,
	const glm::vec3* scales,
	const glm::vec4* rotations,
	const float mod,
	const float h_x, const float h_y,
	const float tan_fovx, const float tan_fovy,
	const float* view_matrix,
	const float4* dL_dray_planes,
	const float3* dL_dray_plane_normals,
	glm::vec3& dL_dmean_acc,
	float dL_dcov_acc[6])
{

	// Either source of gradient may be absent (median depth off / analytic
	// normal off); a null buffer reads as an exact zero gradient.
	const float4 dL_drp_raw = (dL_dray_planes != nullptr)
		? dL_dray_planes[idx] : float4{ 0.0f, 0.0f, 0.0f, 0.0f };
	const glm::vec3 dL_dnormal = (dL_dray_plane_normals != nullptr)
		? glm::vec3(dL_dray_plane_normals[idx].x, dL_dray_plane_normals[idx].y, dL_dray_plane_normals[idx].z)
		: glm::vec3(0.0f);
	const bool has_normal_grad = (dL_dnormal.x != 0.0f) || (dL_dnormal.y != 0.0f) || (dL_dnormal.z != 0.0f);
	if (!has_normal_grad
		&& dL_drp_raw.x == 0.0f && dL_drp_raw.y == 0.0f && dL_drp_raw.z == 0.0f && dL_drp_raw.w == 0.0f)
		return;

	// Forward divided plane.x / plane.y by the focal lengths.
	const float dL_dray_plane_x = dL_drp_raw.x / h_x;
	const float dL_dray_plane_y = dL_drp_raw.y / h_y;
	const float dL_dtc = dL_drp_raw.z;
	const float dL_drsigma_in = dL_drp_raw.w;

	const float3 mean = means[idx];
	float3 t = transformPoint4x3(mean, view_matrix);

	// tc == ||t|| is evaluated on the UNCLAMPED camera position.
	const float rtc = rnorm3df(t.x, t.y, t.z);
	const float3 dL_dt = { t.x * rtc * dL_dtc, t.y * rtc * dL_dtc, t.z * rtc * dL_dtc };

	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	float u = t.x / t.z;
	float v = t.y / t.z;
	t.x = fminf(limx, fmaxf(-limx, u)) * t.z;
	t.y = fminf(limy, fmaxf(-limy, v)) * t.z;
	const float x_grad_mul = (u < -limx || u > limx) ? 0.0f : 1.0f;
	const float y_grad_mul = (v < -limy || v > limy) ? 0.0f : 1.0f;
	u = t.x / t.z;
	v = t.y / t.z;

	const glm::mat3 W = glm::mat3(
		view_matrix[0], view_matrix[4], view_matrix[8],
		view_matrix[1], view_matrix[5], view_matrix[9],
		view_matrix[2], view_matrix[6], view_matrix[10]);

	// --- rebuild the forward intermediates --------------------------------
	glm::mat3 Vrk_inv;
	glm::mat3 cov_cam_inv;
	glm::mat3 Vrk_eigen_vector;
	glm::vec3 Vrk_eigen_value;
	unsigned int min_id = 0;
	bool well_conditioned;

	const bool use_scales = (scales != nullptr && rotations != nullptr);
	if (use_scales)
	{
		// Scale clamp mirrors ray_plane.h::rayCovCamInv exactly.
		glm::mat3 S_inv = glm::mat3(1.0f);
		S_inv[0][0] = 1.0f / fmaxf(fabsf(mod * scales[idx].x), MEDIAN_MIN_SCALE);
		S_inv[1][1] = 1.0f / fmaxf(fabsf(mod * scales[idx].y), MEDIAN_MIN_SCALE);
		S_inv[2][2] = 1.0f / fmaxf(fabsf(mod * scales[idx].z), MEDIAN_MIN_SCALE);

		const glm::mat3 R = quatToMat3(rotations[idx]);
		const glm::mat3 M_inv_cam = S_inv * R * W;
		cov_cam_inv = glm::transpose(M_inv_cam) * M_inv_cam;
		const glm::mat3 M_inv = S_inv * R;
		Vrk_inv = glm::transpose(M_inv) * M_inv;
		well_conditioned = true;
	}
	else
	{
		const float* cov3D = cov3Ds + 6 * idx;
		const glm::mat3 Vrk = glm::mat3(
			cov3D[0], cov3D[1], cov3D[2],
			cov3D[1], cov3D[3], cov3D[4],
			cov3D[2], cov3D[4], cov3D[5]);

		glm_modification::findEigenvaluesSymReal(Vrk, Vrk_eigen_value, Vrk_eigen_vector);
		min_id = findMinFromTriple(Vrk_eigen_value);
		well_conditioned = Vrk_eigen_value[min_id] > 1E-8f;

		if (well_conditioned)
		{
			const glm::mat3 diag = glm::mat3(
				1.f / Vrk_eigen_value[0], 0, 0,
				0, 1.f / Vrk_eigen_value[1], 0,
				0, 0, 1.f / Vrk_eigen_value[2]);
			Vrk_inv = Vrk_eigen_vector * diag * glm::transpose(Vrk_eigen_vector);
		}
		else
		{
			const glm::vec3 eigenvector_min = Vrk_eigen_vector[min_id];
			Vrk_inv = glm::outerProduct(eigenvector_min, eigenvector_min);
		}
		cov_cam_inv = glm::transpose(W) * Vrk_inv * W;
	}

	const float u2 = u * u;
	const float v2 = v * v;
	const float uv = u * v;
	const float l = norm3df(t.x, t.y, t.z);	// CLAMPED position (matches forward)

	const glm::mat3 nJ_inv = glm::mat3(
		v2 + 1, -uv, 0,
		-uv, u2 + 1, 0,
		-u, -v, 0);

	const glm::vec3 uvh = { u, v, 1.0f };
	const glm::vec3 uvh_m = cov_cam_inv * uvh;
	const float vb = glm::dot(uvh_m, uvh);
	const float clamp_vb = fmaxf(vb, MEDIAN_MIN_VB);
	const float ray_len2 = u2 + v2 + 1.0f;
	const float ray_len_inv = rsqrtf(ray_len2);
	const float factor_normal = l / ray_len2;
	const glm::vec3 uvh_m_vb = uvh_m / clamp_vb;
	const glm::vec3 plane = nJ_inv * uvh_m_vb;

	// The forward clamps rsigma; kill the gradient when the clamp was active
	// (or when the Gaussian is degenerate, in which case rsigma == 0).
	float rsigmat = well_conditioned ? sqrtf(fmaxf(vb, 0.0f) / ray_len2) : 0.0f;
	const bool rsigma_clamped = !well_conditioned || !(rsigmat >= 0.0f) || !(rsigmat <= (float)MEDIAN_MAX_RSIGMA);
	const float dL_drsigma = rsigma_clamped ? 0.0f : dL_drsigma_in;

	// --- analytic ray-plane normal (GGGS render_backward.cu:438-516) ------
	//
	//   ray_normal_vector = { -plane.x * factor_normal, -plane.y * factor_normal, -1 }
	//   normal            = normalize(nJ * ray_normal_vector)
	//
	// so the normal gradient enters through (a) `plane` / `factor_normal`,
	// exactly like ray_plane.xy but with a MINUS sign, and (b) `nJ`, which is a
	// function of (u, v, t.z) only.
	glm::vec3 dL_dray_normal_vector = glm::vec3(0.0f);
	float dL_du_nJ = 0.0f;
	float dL_dv_nJ = 0.0f;
	float dL_dz_nJ = 0.0f;
	if (has_normal_grad)
	{
		const glm::mat3 nJ = glm::mat3(
			1.f / t.z, 0.0f, -t.x / (t.z * t.z),
			0.0f, 1.f / t.z, -t.y / (t.z * t.z),
			t.x / l, t.y / l, t.z / l);
		const glm::vec3 ray_normal_vector = { -plane.x * factor_normal, -plane.y * factor_normal, -1.0f };
		const glm::vec3 cam_normal_vector = nJ * ray_normal_vector;
		const float rlen = rnorm3df(cam_normal_vector.x, cam_normal_vector.y, cam_normal_vector.z);

		// Mirrors the forward's degenerate test: there the output falls back to
		// the (plane independent) view direction, so the gradient is zero.
		if (rlen > 0.0f && rlen < 3.0e38f)
		{
			const glm::vec3 normal_vector = cam_normal_vector * rlen;

			// d(normalize(x))^T * g = (g - n * <n, g>) / ||x||.
			//
			// REFERENCE PARITY NOTE: GGGS (render_backward.cu:469) evaluates
			// `rlv = rnorm3df(normal_vector...)` on the ALREADY NORMALISED
			// vector, i.e. rlv == 1, which drops the 1 / ||cam_normal_vector||
			// factor.  That leaves the gradient DIRECTION right but its
			// MAGNITUDE scaled by ||cam_normal_vector||, and it fails a
			// finite-difference gradcheck.  We use the mathematically correct
			// `rlen` here; to reproduce the reference bit for bit, replace
			// `rlen` with 1.0f on the next line only.
			const glm::vec3 dL_dcam_normal_vector =
				(dL_dnormal - normal_vector * glm::dot(normal_vector, dL_dnormal)) * rlen;

			dL_dray_normal_vector = glm::transpose(nJ) * dL_dcam_normal_vector;

			// dL_dnJ[col][row] == dL_dcam_normal_vector[row] * ray_normal_vector[col]
			const glm::mat3 dL_dnJ = glm::outerProduct(dL_dcam_normal_vector, ray_normal_vector);

			// nJ column 2 == (u, v, 1) / sqrt(ray_len2); columns 0/1 carry the
			// 1/t.z and -u/t.z, -v/t.z entries.
			const float aux_nJ = (-dL_dnJ[2][0] * u - dL_dnJ[2][1] * v - dL_dnJ[2][2]) / ray_len2 * ray_len_inv;
			dL_du_nJ = -dL_dnJ[0][2] / t.z + dL_dnJ[2][0] * ray_len_inv + aux_nJ * u;
			dL_dv_nJ = -dL_dnJ[1][2] / t.z + dL_dnJ[2][1] * ray_len_inv + aux_nJ * v;
			dL_dz_nJ = (dL_dnJ[0][0] + dL_dnJ[1][1] - dL_dnJ[0][2] * u - dL_dnJ[1][2] * v) / (-t.z * t.z);
		}
	}

	// --- plane / factor_normal ------------------------------------------
	// ray_plane.xy and ray_normal_vector.xy share the (plane * factor_normal)
	// sub-expression; the normal uses it with a minus sign (GGGS:473-477).
	const float dL_drp_eff_x = dL_dray_plane_x - dL_dray_normal_vector.x;
	const float dL_drp_eff_y = dL_dray_plane_y - dL_dray_normal_vector.y;
	const float dL_dfactor_normal = plane.x * dL_drp_eff_x + plane.y * dL_drp_eff_y;
	const glm::vec2 dL_dplane = glm::vec2(dL_drp_eff_x * factor_normal, dL_drp_eff_y * factor_normal);
	const glm::vec3 dL_dplane_append = glm::vec3(dL_dplane.x, dL_dplane.y, 0.0f);
	const float aux = dL_dplane.x * plane.x + dL_dplane.y * plane.y;

	const glm::vec3 W_uvh = W * uvh;

	// dL_dvb * vb.  vb enters BOTH through the 1/vb of `plane` (the -aux half)
	// and through rsigma = sqrt(vb / ray_len2) (the dL_drsigma half).
	const float dL_dvb_xvb = -aux + dL_drsigma * 0.5f * rsigmat;

	// plane = nJ_inv * (cov_cam_inv * uvh) / vb  -> gradient w.r.t. uvh
	//
	// REFERENCE PARITY NOTE: GGGS (render_backward.cu:484) propagates only the
	// `-aux` half of dL_dvb into (u, v), even though it uses the full
	// dL_dvb_xvb for dL_dVrk a few lines later.  The missing term is
	//     dL_drsigma * rsigmat * uvh_m_vb
	// so dL/d(mean3D) is slightly incomplete whenever dL_drsigma != 0 -- in the
	// reference as well as here.  We stay bit-for-bit faithful to the reference
	// by default; to complete the chain rule, replace `(-aux)` below with
	// `dL_dvb_xvb` (nothing else needs to change -- the ray_len2 path in
	// dL_du_sigma / dL_dv_sigma is separate and is NOT double counted).
	const glm::vec3 dL_duvh_plane = 2.0f * (-aux) * uvh_m_vb										// via vb
		+ (cov_cam_inv / clamp_vb) * glm::transpose(nJ_inv) * dL_dplane_append;					// via uvh_m

	// rsigma = sqrt(vb / ray_len2): explicit ray_len2 path
	const float dL_dray_len2_sigma_x2 = -dL_drsigma * rsigmat / ray_len2;
	const float dL_du_sigma = dL_dray_len2_sigma_x2 * u;
	const float dL_dv_sigma = dL_dray_len2_sigma_x2 * v;

	// nJ_inv depends on u, v
	const glm::mat3 dL_dnJ_inv = glm::outerProduct(dL_dplane_append, uvh_m_vb);
	const float dL_du_plane = dL_duvh_plane.x + (dL_dnJ_inv[0][1] + dL_dnJ_inv[1][0]) * (-v) + 2 * dL_dnJ_inv[1][1] * u - dL_dnJ_inv[2][0];
	const float dL_dv_plane = dL_duvh_plane.y + (dL_dnJ_inv[0][1] + dL_dnJ_inv[1][0]) * (-u) + 2 * dL_dnJ_inv[0][0] * v - dL_dnJ_inv[2][1];

	// factor_normal = l / ray_len2 = t.z / sqrt(ray_len2)
	const float aux_factor = dL_dfactor_normal * (-t.z / ray_len2 * ray_len_inv);
	const float dL_du_factor = aux_factor * u;
	const float dL_dv_factor = aux_factor * v;
	const float dL_dz_factor = dL_dfactor_normal * ray_len_inv;

	const float dL_du = dL_du_nJ + dL_du_plane + dL_du_factor + dL_du_sigma;
	const float dL_dv = dL_dv_nJ + dL_dv_plane + dL_dv_factor + dL_dv_sigma;
	const float dL_dz = dL_dz_nJ + dL_dz_factor;

	// --- gradient w.r.t. the 3D covariance -------------------------------
	glm::mat3 dL_dVrk;
	if (well_conditioned)
	{
		// d(Vrk^-1)/d(Vrk) = -Vrk^-1 (.) Vrk^-1
		dL_dVrk = -glm::outerProduct(Vrk_inv * W_uvh,
			Vrk_inv * (W * glm::transpose(nJ_inv) * dL_dplane_append + W_uvh * dL_dvb_xvb));
		dL_dVrk = dL_dVrk / clamp_vb;
	}
	else
	{
		// Rank deficient precomputed covariance: Vrk^-1 == v_min (.) v_min, so
		// the gradient has to be routed through the eigenvector perturbation.
		dL_dVrk = glm::mat3(0.0f);
		const glm::vec3 nJ_inv_dL_dplane_xvb = glm::transpose(nJ_inv) * dL_dplane_append;
		const glm::mat3 dL_dVrk_inv = glm::outerProduct(W_uvh, W_uvh * dL_dvb_xvb + W * nJ_inv_dL_dplane_xvb) / clamp_vb;
		const glm::vec3 eigenvector_min = Vrk_eigen_vector[min_id];
		const glm::vec3 dL_dvmin = (dL_dVrk_inv + glm::transpose(dL_dVrk_inv)) * eigenvector_min;
		for (int j = 1; j < 3; j++)
		{
			const int k = (j + (int)min_id) % 3;
			const float scale = glm::dot(Vrk_eigen_vector[k], dL_dvmin) / fminf(Vrk_eigen_value[min_id] - Vrk_eigen_value[k], -1e-7f);
			dL_dVrk += glm::outerProduct(Vrk_eigen_vector[k] * scale, eigenvector_min);
		}
	}

	// Accumulate into register-resident dL_dcov_acc and dL_dmean_acc.
	dL_dcov_acc[0] += dL_dVrk[0][0];
	dL_dcov_acc[1] += dL_dVrk[0][1] + dL_dVrk[1][0];
	dL_dcov_acc[2] += dL_dVrk[0][2] + dL_dVrk[2][0];
	dL_dcov_acc[3] += dL_dVrk[1][1];
	dL_dcov_acc[4] += dL_dVrk[1][2] + dL_dVrk[2][1];
	dL_dcov_acc[5] += dL_dVrk[2][2];

	// --- gradient w.r.t. the 3D mean -------------------------------------
	const float tz = 1.0f / t.z;
	const float tz2 = tz * tz;
	const float dL_dtx = x_grad_mul * (dL_du * tz);
	const float dL_dty = y_grad_mul * (dL_dv * tz);
	const float dL_dtz = -(x_grad_mul * dL_du * t.x + y_grad_mul * dL_dv * t.y) * tz2 + dL_dz;

	const float3 dL_dmean = transformVec4x3Transpose(
		{ dL_dtx + dL_dt.x, dL_dty + dL_dt.y, dL_dtz + dL_dt.z }, view_matrix);

	dL_dmean_acc += glm::vec3(dL_dmean.x, dL_dmean.y, dL_dmean.z);
}

// Backward pass for the conversion of scale and rotation to a
// 3D covariance matrix for each Gaussian (reads register-resident dL_dcov3D[6]).
__device__ __forceinline__ void computeCov3D(int idx, const glm::vec3 scale, float mod, const glm::vec4 rot, const float dL_dcov3D[6], glm::vec3* dL_dscales, glm::vec4* dL_drots)
{
	// Recompute (intermediate) results for the 3D covariance computation.
	glm::vec4 q = rot;// / glm::length(rot);
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	glm::mat3 R = glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	glm::mat3 S = glm::mat3(1.0f);

	glm::vec3 s = mod * scale;
	S[0][0] = s.x;
	S[1][1] = s.y;
	S[2][2] = s.z;

	glm::mat3 M = S * R;

	// Convert per-element covariance loss gradients to matrix form
	glm::mat3 dL_dSigma = glm::mat3(
		dL_dcov3D[0], 0.5f * dL_dcov3D[1], 0.5f * dL_dcov3D[2],
		0.5f * dL_dcov3D[1], dL_dcov3D[3], 0.5f * dL_dcov3D[4],
		0.5f * dL_dcov3D[2], 0.5f * dL_dcov3D[4], dL_dcov3D[5]
	);

	// Compute loss gradient w.r.t. matrix M
	// dSigma_dM = 2 * M
	glm::mat3 dL_dM = 2.0f * M * dL_dSigma;

	glm::mat3 Rt = glm::transpose(R);
	glm::mat3 dL_dMt = glm::transpose(dL_dM);

	// Gradients of loss w.r.t. scale
	glm::vec3* dL_dscale = dL_dscales + idx;
	dL_dscale->x = glm::dot(Rt[0], dL_dMt[0]);
	dL_dscale->y = glm::dot(Rt[1], dL_dMt[1]);
	dL_dscale->z = glm::dot(Rt[2], dL_dMt[2]);

	dL_dMt[0] *= s.x;
	dL_dMt[1] *= s.y;
	dL_dMt[2] *= s.z;

	// Gradients of loss w.r.t. normalized quaternion
	glm::vec4 dL_dq;
	dL_dq.x = 2 * z * (dL_dMt[0][1] - dL_dMt[1][0]) + 2 * y * (dL_dMt[2][0] - dL_dMt[0][2]) + 2 * x * (dL_dMt[1][2] - dL_dMt[2][1]);
	dL_dq.y = 2 * y * (dL_dMt[1][0] + dL_dMt[0][1]) + 2 * z * (dL_dMt[2][0] + dL_dMt[0][2]) + 2 * r * (dL_dMt[1][2] - dL_dMt[2][1]) - 4 * x * (dL_dMt[2][2] + dL_dMt[1][1]);
	dL_dq.z = 2 * x * (dL_dMt[1][0] + dL_dMt[0][1]) + 2 * r * (dL_dMt[2][0] - dL_dMt[0][2]) + 2 * z * (dL_dMt[1][2] + dL_dMt[2][1]) - 4 * y * (dL_dMt[2][2] + dL_dMt[0][0]);
	dL_dq.w = 2 * r * (dL_dMt[0][1] - dL_dMt[1][0]) + 2 * x * (dL_dMt[2][0] + dL_dMt[0][2]) + 2 * y * (dL_dMt[1][2] + dL_dMt[2][1]) - 4 * z * (dL_dMt[1][1] + dL_dMt[0][0]);

	// Gradients of loss w.r.t. unnormalized quaternion
	float4* dL_drot = (float4*)(dL_drots + idx);
	*dL_drot = float4{ dL_dq.x, dL_dq.y, dL_dq.z, dL_dq.w };//dnormvdv(float4{ rot.x, rot.y, rot.z, rot.w }, float4{ dL_dq.x, dL_dq.y, dL_dq.z, dL_dq.w });
}

// Fused backward preprocess kernel: combines computeCov2D + computeRayPlaneBackward +
// preprocessCUDA in a single pass with register-resident dL_dcov_local[6] & dL_dmean_local,
// eliminating 55 MB global dL_dcov3D traffic and skipping SH backward when dL_dcolor == 0.
template<int C>
__global__ void preprocessCUDA(
	int P, int D, int M,
	const float3* means,
	const int* radii,
	const float* shs,
	const bool* clamped,
	const glm::vec3* scales,
	const glm::vec4* rotations,
	const float scale_modifier,
	const float* cov3Ds,
	const float* view,
	const float* proj,
	const float focal_x, float focal_y,
	const float tan_fovx, float tan_fovy,
	const glm::vec3* campos,
	const float* dirs,
	const float3* dL_dmean2D,
	const float* dL_dconics,
	glm::vec3* dL_dmeans,
	const float3* dL_dxyz_view,
	float* dL_dcolor,
	float* dL_ddepth,
	float* dL_dcov3D,
	float* dL_dsh,
	glm::vec3* dL_dscale,
	glm::vec4* dL_drot,
	const float4* conic_opacity,
	const float* coefs,
	const float kernel_size,
	const float4* dL_dray_planes,
	const float3* dL_dray_plane_normals,
	const bool do_ray_plane_bwd,
	const float* sh_dc,
	const float* sh_rest,
	int M_rest,
	float* dL_dsh_dc,
	float* dL_dsh_rest)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	// 1. 2D conic backward -> register-resident dL_dmean_local & dL_dcov_local[6]
	glm::vec3 dL_dmean_local(0.0f);
	float dL_dcov_local[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
	computeCov2DDevice(
		idx, means, cov3Ds, focal_x, focal_y, tan_fovx, tan_fovy,
		kernel_size, conic_opacity, coefs, view, dL_dconics,
		dL_dmean_local, dL_dcov_local);

	// 2. GGGS ray-plane / analytic normal backward -> accumulate in registers
	if (do_ray_plane_bwd)
	{
		computeRayPlaneBackwardDevice(
			idx, means, cov3Ds, scales, rotations, scale_modifier,
			focal_x, focal_y, tan_fovx, tan_fovy, view,
			dL_dray_planes, dL_dray_plane_normals,
			dL_dmean_local, dL_dcov_local);
	}

	float3 m = means[idx];

	// 3. Screenspace mean2D backward
	float4 m_hom = transformPoint4x4(m, proj);
	float m_w = 1.0f / (m_hom.w + 0.0000001f);
	float mul1 = (proj[0] * m.x + proj[4] * m.y + proj[8] * m.z + proj[12]) * m_w * m_w;
	float mul2 = (proj[1] * m.x + proj[5] * m.y + proj[9] * m.z + proj[13]) * m_w * m_w;
	const float3 dm2d = dL_dmean2D[idx];
	dL_dmean_local.x += (proj[0] * m_w - proj[3] * mul1) * dm2d.x + (proj[1] * m_w - proj[3] * mul2) * dm2d.y;
	dL_dmean_local.y += (proj[4] * m_w - proj[7] * mul1) * dm2d.x + (proj[5] * m_w - proj[7] * mul2) * dm2d.y;
	dL_dmean_local.z += (proj[8] * m_w - proj[11] * mul1) * dm2d.x + (proj[9] * m_w - proj[11] * mul2) * dm2d.y;

	// 4. Depth / xyz_view backward
	if (dirs == nullptr) {
		const float ddd = dL_ddepth[idx];
		dL_dmean_local.x += view[2] * ddd;
		dL_dmean_local.y += view[6] * ddd;
		dL_dmean_local.z += view[10] * ddd;
	} else {
		const float3 dxyz = dL_dxyz_view[idx];
		dL_dmean_local.x += view[0] * dxyz.x + view[1] * dxyz.y + view[2] * dxyz.z;
		dL_dmean_local.y += view[4] * dxyz.x + view[5] * dxyz.y + view[6] * dxyz.z;
		dL_dmean_local.z += view[8] * dxyz.x + view[9] * dxyz.y + view[10] * dxyz.z;
	}

	// Single global write of dL_dmeans[idx] (computeColorFromSH accumulates into it if non-zero)
	dL_dmeans[idx] = dL_dmean_local;

	// 5. SH backward with zero-grad early-out
	if ((shs || sh_dc) && (dL_dcolor[3 * idx + 0] != 0.0f || dL_dcolor[3 * idx + 1] != 0.0f || dL_dcolor[3 * idx + 2] != 0.0f))
		computeColorFromSH(idx, D, M, (glm::vec3*)means, *campos, shs, sh_dc, sh_rest, M_rest, clamped, (glm::vec3*)dL_dcolor, (glm::vec3*)dL_dmeans, (glm::vec3*)dL_dsh, (glm::vec3*)dL_dsh_dc, (glm::vec3*)dL_dsh_rest);

	// 6. Scale / rotation backward from register-resident dL_dcov_local[6], or write out dL_dcov3D if precomp
	if (scales)
		computeCov3D(idx, scales[idx], scale_modifier, rotations[idx], dL_dcov_local, dL_dscale, dL_drot);
	if (dL_dcov3D != nullptr)
	{
		#pragma unroll
		for (int i = 0; i < 6; i++)
			dL_dcov3D[6 * idx + i] = dL_dcov_local[i];
	}
}

// float3 is three CONTIGUOUS floats, so &v.x + ch addresses channel `ch`.
__device__ __forceinline__ void atomicAddFloat3Channel(float3* base, int idx, int ch, float v)
{
	atomicAdd(&(base[idx].x) + ch, v);
}

__device__ __forceinline__ float warpReduceSum(float val)
{
	val += __shfl_down_sync(0xffffffffu, val, 16);
	val += __shfl_down_sync(0xffffffffu, val, 8);
	val += __shfl_down_sync(0xffffffffu, val, 4);
	val += __shfl_down_sync(0xffffffffu, val, 2);
	val += __shfl_down_sync(0xffffffffu, val, 1);
	return val;
}

__device__ __forceinline__ void warpReduceAtomicAdd(
	float val, bool active, bool single_hit, int lane, float* dst)
{
	const float s = warpReduceSum(val);
	if (lane == 0 && s != 0.0f)
		atomicAdd(dst, s);
}

__device__ __forceinline__ void warpReduceAtomicAddFloat3(
	float val, bool active, bool single_hit, int lane, float3* dst, int idx, int ch)
{
	const float s = warpReduceSum(val);
	if (lane == 0 && s != 0.0f)
		atomicAddFloat3Channel(dst, idx, ch, s);
}

// Dedicated GGGS continuous median-depth backward kernel.
// Split from BACKWARD::renderCUDA so main backward drops below 80 regs (3+ blocks/SM)
// and this kernel carries zero color/normal/depth/object state.
// Uses warp-uniform traversal + __ballot_sync fast-skip + 32-lane warpReduceSum
// before lane-0 atomicAdd (up to 32x less global atomic contention).
static int getFastExpFlagBwd()
{
	static int flag = -1;
	if (flag < 0)
	{
		const char* e = std::getenv("VCR_FAST_EXP");
		flag = (e && e[0] == '1') ? 1 : 0;
	}
	return flag;
}

template <bool FAST_EXP>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
medianDepthBackwardCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float4* __restrict__ conic_opacity,
	const float* __restrict__ dirs,
	const uint32_t* __restrict__ n_contrib,
	float3* __restrict__ dL_dmean2D,
	float3* __restrict__ dL_dmean2D_densify,
	float4* __restrict__ dL_dconic2D,
	float* __restrict__ dL_dopacity,
	const float4* __restrict__ ray_planes,
	const float* __restrict__ coefs,
	const float focal_x, const float focal_y,
	const uint32_t* __restrict__ max_contrib,
	const float* __restrict__ median_t,
	const float* __restrict__ median_dTdt,
	const float* __restrict__ median_valid,
	const float* __restrict__ dL_dmedian_depth,
	float4* __restrict__ dL_dray_planes,
	const float kernel_size,
	const bool median_depth_opacity_grad,
	const bool median_depth_densify_grad,
	const uint32_t* __restrict__ sorted_tile_ids,
	const uint32_t* __restrict__ warp_hit_bmp,
	const uint32_t* __restrict__ warp_med_bwd_bmp)
{
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint32_t block_id = (sorted_tile_ids != nullptr)
		? sorted_tile_ids[block.group_index().x]
		: (block.group_index().y * horizontal_blocks + block.group_index().x);
	const uint32_t tile_x = block_id % horizontal_blocks;
	const uint32_t tile_y = block_id / horizontal_blocks;
	const uint2 pix_min = { tile_x * BLOCK_X, tile_y * BLOCK_Y };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x, (float)pix.y };
	const bool inside = pix.x < W && pix.y < H;
	const int lane = block.thread_rank() & 31;

	float dir_z_cam;
	if (dirs != nullptr && inside)
	{
		const float dx = dirs[pix_id];
		const float dy = dirs[H * W + pix_id];
		const float dz = dirs[2 * H * W + pix_id];
		dir_z_cam = dz * rnorm3df(dx, dy, dz);
	}
	else
	{
		const float2 pixnf = {
			(pixf.x - (float)(W - 1) * 0.5f) / focal_x,
			(pixf.y - (float)(H - 1) * 0.5f) / focal_y };
		dir_z_cam = rnorm3df(pixnf.x, pixnf.y, 1.0f);
	}

	float t_med = 0.0f;
	float K = 0.0f;
	bool m_valid = false;
	if (inside && median_valid[pix_id] > 0.5f)
	{
		const float dL_dm = dL_dmedian_depth[pix_id];
		const float neg_slope = -median_dTdt[pix_id];
		t_med = median_t[pix_id];
		if (dL_dm != 0.0f && neg_slope > MEDIAN_MIN_SLOPE && t_med > 0.0f)
		{
			K = (dL_dm * dir_z_cam) / neg_slope;
			m_valid = true;
		}
	}

	const uint2 range = ranges[block_id];
	const int tile_len = (int)(range.y - range.x);
	const int m_max = min(tile_len, (int)max_contrib[block_id]);
	const int m_rounds = ((uint32_t)m_max + BLOCK_SIZE - 1) / BLOCK_SIZE;
	const uint32_t last_contributor = inside ? n_contrib[pix_id] : 0;

	const size_t word_base = (size_t)(range.x >> 5) + block_id;
	const int warp_id = block.thread_rank() >> 5;
	const uint32_t warp_end = min((uint32_t)m_max,
		WarpBitmap::warpReduceMax(m_valid ? last_contributor : 0u));

	const float ddelx_dx = 0.5f * W;
	const float ddely_dy = 0.5f * H;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
	__shared__ float4 collected_ray_planes[BLOCK_SIZE];
	__shared__ float collected_coefs[BLOCK_SIZE];

	for (int i = 0; i < m_rounds; i++)
	{
		const uint32_t g_base = i * BLOCK_SIZE;
		// Only valid median lanes can request a word. Their prefixes are
		// bounded by the forward solver's (possibly tighter) tile maximum.
		if (__syncthreads_and(g_base >= warp_end))
			break;
		const uint32_t* bitmap = warp_med_bwd_bmp;
		if (bitmap && g_base >= WarpBitmap::BITMAP_MAX_GAUSSIANS)
			bitmap = warp_hit_bmp;
		uint32_t lane_word = 0u;
		if (bitmap)
		{
			lane_word = WarpBitmap::loadWord(bitmap, word_base, warp_id, lane, g_base, warp_end);
			if (!__syncthreads_or(lane_word != 0u))
				continue;
		}
		const int progress = g_base + block.thread_rank();
		if (progress < m_max)
		{
			const int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
			collected_ray_planes[block.thread_rank()] = ray_planes[coll_id];
			collected_coefs[block.thread_rank()] = coefs[coll_id];
		}
		block.sync();

		if (g_base >= warp_end)
			continue;
		WarpBitmap::RoundIterator<false> entries(lane_word, 0,
			bitmap ? -1 : min(BLOCK_SIZE, (int)(warp_end - g_base)));
		for (int j = entries.next(); j >= 0; j = entries.next())
		{
			const uint32_t g_idx = g_base + j;
			const bool active = m_valid && g_idx < last_contributor;

			bool hit = false;
			bool in_gauss = false;
			float2 d = { 0.0f, 0.0f };
			float G = 0.0f;
			float4 con_o = { 0.0f, 0.0f, 0.0f, 0.0f };
			float4 rp = { 0.0f, 0.0f, 0.0f, 0.0f };
			float dL_dt_peak = 0.0f;
			float dL_drsigma_m = 0.0f;
			float dL_dalpha_m = 0.0f;

			if (active)
			{
				const float2 xy = collected_xy[j];
				d = { xy.x - pixf.x, xy.y - pixf.y };
				con_o = collected_conic_opacity[j];
				const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
				if (power <= 0.0f && power >= -5.542f)
				{
					// Bit-exact pre-exp depth rejection: skip exp(power) when neither behind peak nor within 8-sigma.
					rp = collected_ray_planes[j];
					const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
					const float rsigma = rp.w;
					const bool behind_peak = (t_med > t_peak);
					const float t_delta = (t_med - t_peak) * rsigma;
					const float abs_delta = fabsf(t_delta);
					if (behind_peak || abs_delta < 8.0f)
					{
						G = FAST_EXP ? __expf(power) : exp(power);
						const float alpha = min(0.99f, con_o.w * G);
						if (alpha >= 1.0f / 255.0f)
						{
							hit = true;
							in_gauss = (rsigma > 0.0f) && (abs_delta < 8.0f);
							float G_exp = 0.0f;
							float dL_dGt = 0.0f;
							if (in_gauss)
							{
								G_exp = FAST_EXP ? __expf(-0.5f * t_delta * t_delta) : expf(-0.5f * t_delta * t_delta);
								const float Gt = alpha * G_exp;
								dL_dGt = K * 0.25f / (1.0f - Gt);
								dL_dGt = behind_peak ? dL_dGt : -dL_dGt;
								const float dL_ddelta = -dL_dGt * Gt * t_delta;
								dL_drsigma_m = dL_ddelta * (t_med - t_peak);
								dL_dt_peak = -dL_ddelta * rsigma;
							}
							dL_dalpha_m = dL_dGt * G_exp
								- K * (behind_peak ? (0.5f / (1.0f - alpha)) : 0.0f);
						}
					}
				}
			}

			const unsigned int hit_mask = __ballot_sync(0xffffffffu, hit);
			if (hit_mask == 0u)
				continue;

			const int global_id = collected_id[j];
			const unsigned int ig_mask = __ballot_sync(0xffffffffu, in_gauss);
			if (ig_mask != 0u)
			{
				if (median_depth_densify_grad)
				{
					const float dL_ddelx_m = in_gauss ? (dL_dt_peak * rp.x * ddelx_dx) : 0.0f;
					const float dL_ddely_m = in_gauss ? (dL_dt_peak * rp.y * ddely_dy) : 0.0f;
					const float s_mx = warpReduceSum(dL_ddelx_m);
					const float s_my = warpReduceSum(dL_ddely_m);
					const float s_ax = dL_dmean2D_densify ? warpReduceSum(fabsf(dL_ddelx_m)) : 0.0f;
					const float s_ay = dL_dmean2D_densify ? warpReduceSum(fabsf(dL_ddely_m)) : 0.0f;
					if (lane == 0)
					{
						if (s_mx != 0.0f) atomicAdd(&dL_dmean2D[global_id].x, s_mx);
						if (s_my != 0.0f) atomicAdd(&dL_dmean2D[global_id].y, s_my);
						if (dL_dmean2D_densify && s_ax != 0.0f) atomicAdd(&dL_dmean2D_densify[global_id].x, s_ax);
						if (dL_dmean2D_densify && s_ay != 0.0f) atomicAdd(&dL_dmean2D_densify[global_id].y, s_ay);
					}
				}
				const float s_rpx = warpReduceSum(in_gauss ? (dL_dt_peak * d.x) : 0.0f);
				const float s_rpy = warpReduceSum(in_gauss ? (dL_dt_peak * d.y) : 0.0f);
				const float s_rpz = warpReduceSum(in_gauss ? dL_dt_peak : 0.0f);
				const float s_rpw = warpReduceSum(in_gauss ? dL_drsigma_m : 0.0f);
				if (lane == 0)
				{
					if (s_rpx != 0.0f) atomicAdd(&dL_dray_planes[global_id].x, s_rpx);
					if (s_rpy != 0.0f) atomicAdd(&dL_dray_planes[global_id].y, s_rpy);
					if (s_rpz != 0.0f) atomicAdd(&dL_dray_planes[global_id].z, s_rpz);
					if (s_rpw != 0.0f) atomicAdd(&dL_dray_planes[global_id].w, s_rpw);
				}
			}

			const float dL_dG_m = hit ? (con_o.w * dL_dalpha_m) : 0.0f;
			const float gdx = G * d.x;
			const float gdy = G * d.y;
			const float s_cx = warpReduceSum(hit ? (-0.5f * gdx * d.x * dL_dG_m) : 0.0f);
			const float s_cy = warpReduceSum(hit ? (-0.5f * gdx * d.y * dL_dG_m) : 0.0f);
			const float s_cw = warpReduceSum(hit ? (-0.5f * gdy * d.y * dL_dG_m) : 0.0f);
			if (lane == 0)
			{
				if (s_cx != 0.0f) atomicAdd(&dL_dconic2D[global_id].x, s_cx);
				if (s_cy != 0.0f) atomicAdd(&dL_dconic2D[global_id].y, s_cy);
				if (s_cw != 0.0f) atomicAdd(&dL_dconic2D[global_id].w, s_cw);
			}

			if (median_depth_opacity_grad)
			{
				const float coef = collected_coefs[j];
				const float s_raw = warpReduceSum(hit ? (G * dL_dalpha_m) : 0.0f);
				if (lane == 0 && s_raw != 0.0f)
				{
					atomicAdd(&(dL_dopacity[global_id]), s_raw * coef);
					if (kernel_size > 0.0f)
						atomicAdd(&dL_dconic2D[global_id].z, s_raw);
				}
			}
		}
	}
}

// Backward version of the rendering procedure.
template <uint32_t C, uint32_t O, bool ANALYTIC_NORMAL, bool HAS_PY_NORMALS, bool HAS_DIRS, bool HAS_OBJECTS, bool HAS_KERNEL_SIZE>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y, 3)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float* __restrict__ bg_color,
	const float2* __restrict__ points_xy_image,
	const float3* __restrict__ points_xyz_view,
	const float4* __restrict__ conic_opacity,
	const float* __restrict__ colors,
	const float* __restrict__ depths,
	const float* __restrict__ normals,
	const float* __restrict__ objects,
	const float* __restrict__ dirs,
	const float* __restrict__ alpha,
	const float* __restrict__ depth,
	const float* __restrict__ final_Ts,
	const uint32_t* __restrict__ n_contrib,
	const float* __restrict__ dL_dpixels,
	float3* __restrict__ dL_dmean2D,
	float3* __restrict__ dL_dmean2D_densify,
	float3* __restrict__ dL_dxyz_view,
	float4* __restrict__ dL_dconic2D,
	float* __restrict__ dL_dopacity,
	float* __restrict__ dL_dcolors,
	float* __restrict__ dL_ddepths,
	float* __restrict__ dL_dnormals,
	float* __restrict__ dL_dobjects,
	const bool* __restrict__ inside_gs,
	const float* __restrict__ coefs,
	const uint32_t* __restrict__ max_contrib,
	const float kernel_size,
	// --- GGGS analytic ray-plane normal -----------------------------------
	const float3* __restrict__ ray_plane_normals,
	float3* __restrict__ dL_dray_plane_normals,
	const uint32_t* __restrict__ sorted_tile_ids,
	const uint32_t* __restrict__ warp_hit_bmp
)
{
	// We rasterize again. Compute necessary block info.
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint32_t block_id = (sorted_tile_ids != nullptr)
		? sorted_tile_ids[block.group_index().x]
		: (block.group_index().y * horizontal_blocks + block.group_index().x);
	const uint32_t tile_x = block_id % horizontal_blocks;
	const uint32_t tile_y = block_id / horizontal_blocks;
	const uint2 pix_min = { tile_x * BLOCK_X, tile_y * BLOCK_Y };
	const uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x, (float)pix.y };
	const int lane = block.thread_rank() & 31;

	const bool inside = pix.x < W&& pix.y < H;
	const uint2 range = ranges[block_id];

	// Start reverse traversal at `range.x + max_contrib[block_id]` instead of
	// `range.y`: forward already exited once every pixel in this tile reached
	// T < 0.0001, so all entries in [max_contrib, range.y - range.x) are
	// guaranteed occluded for every pixel in the block.
	const int tile_len = (int)(range.y - range.x);
	const int max_c = min(tile_len, (int)max_contrib[block_id]);
	const int rounds = ((uint32_t)max_c + BLOCK_SIZE - 1) / BLOCK_SIZE;
	const size_t word_base = (size_t)(range.x >> 5) + block_id;
	const int warp_id = block.thread_rank() >> 5;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float collected_n_dot_x[HAS_DIRS ? BLOCK_SIZE : 1];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
	__shared__ float collected_colors[C * BLOCK_SIZE];
	__shared__ float collected_depths[(!HAS_DIRS) ? BLOCK_SIZE : 1];
	__shared__ float collected_normals[HAS_PY_NORMALS ? (3 * BLOCK_SIZE) : 1];
	__shared__ float collected_objects[HAS_OBJECTS ? (O * BLOCK_SIZE) : 1];
	__shared__ bool collected_inside[BLOCK_SIZE];
	__shared__ float collected_coefs[HAS_KERNEL_SIZE ? BLOCK_SIZE : 1];
	__shared__ float3 collected_anormals[ANALYTIC_NORMAL ? BLOCK_SIZE : 1];

	// In the forward, we stored the final value for T, the
	// product of all (1 - alpha) factors. 
	const float T_final = inside ? final_Ts[pix_id] : 0;
	float T = T_final;
	const float weight_final = inside ? alpha[pix_id] : 1; // 1 ??
	const float inv_weight_final = 1.0f / weight_final;
	const float depth_final = inside ? depth[pix_id] : 1;


	const float final_D = 0;
	const float final_D2 = 0;
	const float final_A = 0;
	const float dL_dreg = 0;
	float last_dL_dT = 0;
	if (NUM_DIST) {
		const float final_D = inside ? final_Ts[pix_id + H * W] : 0;
		const float final_D2 = inside ? final_Ts[pix_id + 2 * H * W] : 0;
		const float final_A = 1 - T_final;
		const float dL_dreg = inside ? dL_dpixels[DISTORTION_OFFSET * H * W + pix_id] : 0;
	}

	// We start from the back. The ID of the last contributing
	// Gaussian is known from each pixel from the forward.
	const int last_contributor = inside ? n_contrib[pix_id] : 0;
	const int warp_max_c = __reduce_max_sync(0xffffffffu, last_contributor);

	float accum_rec[C] = { 0 };
	float dL_dpixel[C];
	float accum_depth_rec = 0;
	float accum_depth_rec2 = 0;
	float dL_dpixel_depth;
	float accum_depth1_rec = 0;
	float accum_depth2_rec = 0;
	float dL_dpixel_depth1;
	float dL_dpixel_depth2;
	float accum_normal_rec[3] = { 0 };
	float accum_normal_rec2 = 0;
	float dL_dpixel_normal[3];
	float accum_rec_obj[HAS_OBJECTS ? O : 1] = { 0 };
	float dL_dpixel_obj[HAS_OBJECTS ? O : 1];
	float accum_alpha_rec = 0;
	float dL_dalpha;
	float3 dir_pix;
	float bg_dot_dpixel = 0.0f;
	if (inside) {
		for (int i = 0; i < C; i++) {
			dL_dpixel[i] = dL_dpixels[i * H * W + pix_id];
			bg_dot_dpixel += bg_color[i] * dL_dpixel[i];
		}

		dL_dpixel_depth = dL_dpixels[DEPTH_OFFSET * H * W + pix_id];
		if (NUM_DEPTH2) {
			dL_dpixel_depth1 = dL_dpixels[DEPTH2_OFFSET * H * W + pix_id];
			dL_dpixel_depth2 = dL_dpixels[(DEPTH2_OFFSET + 1) * H * W + pix_id];
		}
		for (int i = 0; i < 3; i++)
			dL_dpixel_normal[i] = dL_dpixels[(NORMAL_OFFSET + i) * H * W + pix_id];
		if constexpr (HAS_OBJECTS) {
			for (int i = 0; i < O; i++)
				dL_dpixel_obj[i] = dL_dpixels[(OBJECT_OFFSET + i) * H * W + pix_id];
		}
		dL_dalpha = dL_dpixels[ALPHA_OFFSET * H * W + pix_id];

		if constexpr (HAS_DIRS)
		{
			dir_pix = {dirs[pix_id], dirs[H * W + pix_id], dirs[2 * H * W + pix_id]};
		}
	}

	float last_alpha = 0;
	float last_color[C] = { 0 };
	float last_depth = 0;
	float last_normal[3] = { 0 };
	float last_object[HAS_OBJECTS ? O : 1] = { 0 };

	// Gradient of pixel coordinate w.r.t. normalized
	// screen-space viewport corrdinates (-1 to 1)
	const float ddelx_dx = 0.5f * W;
	const float ddely_dy = 0.5f * H;

	// Gate off the dead render_depth gradient chain when dL_dpixel_depth == 0
	// (e.g. depth_mode == "median"): saves 6 zero atomicAdds + division per hit
	// and prevents grazing-angle pro_dot == 0 from producing 0 * inf = NaN.
	const bool has_depth_grad = inside && ((dL_dpixel_depth != 0.0f) || (NUM_DEPTH2 != 0) || (NUM_DIST != 0));

	// Sparse batches share forward's 256-entry boundaries. Only the dense
	// reference path loads from max_c - 1 backwards into shared memory.
	for (int r = rounds - 1; r >= 0; --r)
	{
		const int g_base = r * BLOCK_SIZE;
		const int dense_top = max_c - (rounds - 1 - r) * BLOCK_SIZE;
		uint32_t lane_word = 0u;
		if (warp_hit_bmp)
		{
			lane_word = WarpBitmap::loadWord(warp_hit_bmp, word_base, warp_id, lane,
				g_base, min(max_c, warp_max_c));
			if (!__syncthreads_or(lane_word != 0u))
				continue;
		}
		else
			block.sync();

		const int tid = block.thread_rank();
		const int progress = warp_hit_bmp ? g_base + tid : dense_top - 1 - tid;
		if ((unsigned)progress < (unsigned)max_c)
		{
			const int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
			for (int ch = 0; ch < C; ch++)
				collected_colors[ch * BLOCK_SIZE + block.thread_rank()] = colors[coll_id * C + ch];
			if constexpr (!HAS_DIRS)
				collected_depths[block.thread_rank()] = depths[coll_id];
			float3 n_geo_tid = { 0.0f, 0.0f, 0.0f };
			if constexpr (HAS_PY_NORMALS)
			{
				n_geo_tid = { normals[coll_id * 3], normals[coll_id * 3 + 1], normals[coll_id * 3 + 2] };
				collected_normals[0 * BLOCK_SIZE + block.thread_rank()] = n_geo_tid.x;
				collected_normals[1 * BLOCK_SIZE + block.thread_rank()] = n_geo_tid.y;
				collected_normals[2 * BLOCK_SIZE + block.thread_rank()] = n_geo_tid.z;
			}
			if constexpr (HAS_OBJECTS) {
				for (int ch = 0; ch < O; ch++)
					collected_objects[ch * BLOCK_SIZE + block.thread_rank()] = objects[coll_id * O + ch];
			}
			collected_inside[block.thread_rank()] = inside_gs == nullptr || inside_gs[coll_id];
			if constexpr (HAS_KERNEL_SIZE)
				collected_coefs[block.thread_rank()] = coefs[coll_id];
			if constexpr (ANALYTIC_NORMAL)
			{
				const float3 an = ray_plane_normals[coll_id];
				collected_anormals[block.thread_rank()] = an;
				if constexpr (!HAS_PY_NORMALS)
					n_geo_tid = an;
			}
			if constexpr (HAS_DIRS)
				collected_n_dot_x[block.thread_rank()] = dot(n_geo_tid, points_xyz_view[coll_id]);
		}
		block.sync();

		if (warp_hit_bmp && g_base >= warp_max_c)
			continue;
		WarpBitmap::RoundIterator<true> entries(lane_word, max(0, dense_top - warp_max_c),
			warp_hit_bmp ? -1 : min(BLOCK_SIZE, dense_top));
		for (int j = entries.next(); j >= 0; j = entries.next())
		{
			const uint32_t cur_contrib = warp_hit_bmp ? g_base + j : dense_top - 1 - j;
			bool hit = inside && (cur_contrib < (uint32_t)last_contributor);

			const float2 xy = collected_xy[j];
			const bool inside_g = collected_inside[j];
			const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			const float4 con_o = collected_conic_opacity[j];

			float G = 0.0f;
			float alpha = 0.0f;
			float3 normal_geo = { 0.0f, 0.0f, 0.0f };
			float3 normal_out = { 0.0f, 0.0f, 0.0f };
			float c_d = 0.0f;

			if (hit)
			{
				const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
				if (power > 0.0f || power < -5.542f)
				{
					hit = false;
				}
				else
				{
					G = exp(power);
					alpha = min(0.99f, con_o.w * G);
					if (alpha < 1.0f / 255.0f)
					{
						hit = false;
					}
					else
					{
						if constexpr (ANALYTIC_NORMAL)
						{
							normal_out = collected_anormals[j];
							if constexpr (HAS_PY_NORMALS)
								normal_geo = float3{ collected_normals[j], collected_normals[BLOCK_SIZE + j], collected_normals[2 * BLOCK_SIZE + j] };
							else
								normal_geo = normal_out;
						}
						else
						{
							normal_geo = { collected_normals[j], collected_normals[BLOCK_SIZE + j], collected_normals[2 * BLOCK_SIZE + j] };
							normal_out = normal_geo;
						}
						if constexpr (HAS_DIRS)
							c_d = (collected_n_dot_x[j] / dot(normal_geo, dir_pix)) * dir_pix.z;
						else
							c_d = collected_depths[j];
						if (c_d < NEAR_PLANE)
							hit = false;
					}
				}
			}

			const unsigned int hit_mask = __ballot_sync(0xffffffffu, hit);
			if (hit_mask == 0u)
				continue;

			const int global_id = collected_id[j];
			float dchannel_dcolor = 0.0f;
			if (hit)
			{
				T = T / (1.f - alpha);
				dchannel_dcolor = alpha * T;
			}
			const float dchannel_ddepth = dchannel_dcolor;
			const float dchannel_dnormal = dchannel_dcolor;

			float dL_dopa = 0.0f;
			for (int ch = 0; ch < C; ch++)
			{
				float g_col = 0.0f;
				if (hit)
				{
					const float c = collected_colors[ch * BLOCK_SIZE + j];
					accum_rec[ch] = last_alpha * last_color[ch] + (1.f - last_alpha) * accum_rec[ch];
					last_color[ch] = c;
					const float dL_dchannel = dL_dpixel[ch];
					dL_dopa += (c - accum_rec[ch]) * dL_dchannel;
					g_col = dchannel_dcolor * dL_dchannel;
				}
				const float s_col = warpReduceSum(g_col);
				if (lane == 0 && s_col != 0.0f)
					atomicAdd(&(dL_dcolors[global_id * C + ch]), s_col);
			}

			if (inside_g) {
				float3 dL_dnormal_depth = { 0.0f, 0.0f, 0.0f };
				bool write_normal_depth = false;
				const unsigned int depth_mask = __ballot_sync(0xffffffffu, hit && has_depth_grad);
				if (depth_mask != 0u)
				{
					float3 g_xyz = { 0.0f, 0.0f, 0.0f };
					float g_dd = 0.0f;
					if (hit && has_depth_grad)
					{
						accum_depth_rec = last_alpha * last_depth + (1.f - last_alpha) * accum_depth_rec;
						accum_depth_rec2 = last_alpha + (1.f - last_alpha) * accum_depth_rec2;
						dL_dopa += (((c_d - accum_depth_rec) - depth_final * (1 - accum_depth_rec2)) / weight_final) * dL_dpixel_depth;
						float dL_dd_j = (dchannel_ddepth / weight_final) * dL_dpixel_depth;

						if (NUM_DEPTH2) {
							const float depth_ndc = (FAR_PLANE * c_d - FAR_PLANE * NEAR_PLANE) / ((FAR_PLANE - NEAR_PLANE) * c_d);
							float dmax_t_dd = (FAR_PLANE * NEAR_PLANE) / ((FAR_PLANE - NEAR_PLANE) * c_d * c_d);
							dL_dd_j += dchannel_ddepth * dmax_t_dd * dL_dpixel_depth1;
							dL_dd_j += 2.0f * dchannel_ddepth * depth_ndc * dmax_t_dd * dL_dpixel_depth2;
							#if DETACH_WEIGHT
								;
							#else
								accum_depth1_rec = last_alpha * depth_ndc + (1.f - last_alpha) * accum_depth1_rec;
								dL_dopa += (c_d - accum_depth1_rec) * dL_dpixel_depth1;
								accum_depth2_rec = last_alpha * depth_ndc * depth_ndc + (1.f - last_alpha) * accum_depth2_rec;
								dL_dopa += (c_d - accum_depth2_rec) * dL_dpixel_depth2;
							#endif
						}

						if (NUM_DIST) {
							const float depth_ndc = (FAR_PLANE * c_d - FAR_PLANE * NEAR_PLANE) / ((FAR_PLANE - NEAR_PLANE) * c_d);
							float dmax_t_dd = (FAR_PLANE * NEAR_PLANE) / ((FAR_PLANE - NEAR_PLANE) * c_d * c_d);
							dL_dd_j += 2.0f * (T * alpha) * (depth_ndc * final_A - final_D) * dL_dreg * dmax_t_dd;
							float dL_dweight = 0.0f;
							#if DETACH_WEIGHT
								dL_dweight = 0.f;
							#else
								dL_dweight += (final_D2 + depth_ndc * depth_ndc * final_A - 2 * depth_ndc * final_D) * dL_dreg;
								dL_dalpha += dL_dweight - last_dL_dT;
								last_dL_dT = dL_dweight * alpha + (1 - alpha) * last_dL_dT;
							#endif
						}

						if (dirs != nullptr) {
							const float pro_dot = dot(normal_geo, dir_pix);
							if (fabsf(pro_dot) > 1e-8f) {
								const float3 xyz = points_xyz_view[global_id];
								dL_dnormal_depth = dL_dd_j * dir_pix.z * (pro_dot * xyz - dir_pix * collected_n_dot_x[j]) / (pro_dot * pro_dot);
								g_xyz = dL_dd_j * dir_pix.z * normal_geo / pro_dot;
								write_normal_depth = true;
							}
						} else {
							g_dd = dL_dd_j;
						}
					}

					if (dirs != nullptr) {
						const float s_xx = warpReduceSum(g_xyz.x);
						const float s_xy = warpReduceSum(g_xyz.y);
						const float s_xz = warpReduceSum(g_xyz.z);
						if (lane == 0) {
							if (s_xx != 0.0f) atomicAdd(&(dL_dxyz_view[global_id].x), s_xx);
							if (s_xy != 0.0f) atomicAdd(&(dL_dxyz_view[global_id].y), s_xy);
							if (s_xz != 0.0f) atomicAdd(&(dL_dxyz_view[global_id].z), s_xz);
						}
					} else {
						const float s_dd = warpReduceSum(g_dd);
						if (lane == 0 && s_dd != 0.0f)
							atomicAdd(&(dL_ddepths[global_id]), s_dd);
					}
				}

				const unsigned int wnd_mask = __ballot_sync(0xffffffffu, write_normal_depth);
				if (hit)
					accum_normal_rec2 = last_alpha + (1.f - last_alpha) * accum_normal_rec2;
				const float one_minus_anr2 = 1.0f - accum_normal_rec2;
				for (int ch = 0; ch < 3; ch++)
				{
					float g_nb = 0.0f;
					if (hit)
					{
						const float n = index(normal_out, ch);
						accum_normal_rec[ch] = last_alpha * last_normal[ch] + (1.f - last_alpha) * accum_normal_rec[ch];
						last_normal[ch] = n;
						const float dL_dchannel = dL_dpixel_normal[ch];
						dL_dopa += (((n - accum_normal_rec[ch]) - last_normal[ch] * one_minus_anr2) * inv_weight_final) * dL_dchannel;
						g_nb = (dchannel_dnormal * inv_weight_final) * dL_dchannel;
					}
					const float s_nb = warpReduceSum(g_nb);
					if (lane == 0 && s_nb != 0.0f)
					{
						if constexpr (ANALYTIC_NORMAL)
							atomicAddFloat3Channel(dL_dray_plane_normals, global_id, ch, s_nb);
						else
							atomicAdd(&(dL_dnormals[global_id * 3 + ch]), s_nb);
					}
					if (wnd_mask != 0u)
					{
						const float s_nd = warpReduceSum(write_normal_depth ? index(dL_dnormal_depth, ch) : 0.0f);
						if (lane == 0 && s_nd != 0.0f)
						{
							if constexpr (HAS_PY_NORMALS)
								atomicAdd(&(dL_dnormals[global_id * 3 + ch]), s_nd);
							else
								atomicAddFloat3Channel(dL_dray_plane_normals, global_id, ch, s_nd);
						}
					}
				}
			}

			if constexpr (HAS_OBJECTS) {
				for (int ch = 0; ch < O; ch++)
				{
					float g_obj = 0.0f;
					if (hit)
					{
						const float o = collected_objects[ch * BLOCK_SIZE + j];
						accum_rec_obj[ch] = last_alpha * last_object[ch] + (1.f - last_alpha) * accum_rec_obj[ch];
						last_object[ch] = o;
						const float dL_dchannel_obj = dL_dpixel_obj[ch];
						dL_dalpha += (o - accum_rec_obj[ch]) * dL_dchannel_obj;
						g_obj = dchannel_dcolor * dL_dchannel_obj;
					}
					const float s_obj = warpReduceSum(g_obj);
					if (lane == 0 && s_obj != 0.0f)
						atomicAdd(&(dL_dobjects[global_id * O + ch]), s_obj);
				}
			}

			float dL_dG = 0.0f;
			float gdx = 0.0f;
			float gdy = 0.0f;
			float dG_ddelx = 0.0f;
			float dG_ddely = 0.0f;
			if (hit)
			{
				accum_alpha_rec = last_alpha + (1.f - last_alpha) * accum_alpha_rec;
				dL_dopa += (1 - accum_alpha_rec) * dL_dalpha;
				dL_dopa *= T;
				last_alpha = alpha;
				last_depth = c_d;

				dL_dopa += (-T_final / (1.f - alpha)) * bg_dot_dpixel;

				dL_dG = con_o.w * dL_dopa;
				gdx = G * d.x;
				gdy = G * d.y;
				dG_ddelx = -gdx * con_o.x - gdy * con_o.y;
				dG_ddely = -gdy * con_o.z - gdx * con_o.y;
			}

			const float g_m2dx = hit ? (dL_dG * dG_ddelx * ddelx_dx) : 0.0f;
			const float g_m2dy = hit ? (dL_dG * dG_ddely * ddely_dy) : 0.0f;
			const float s_m2dx = warpReduceSum(g_m2dx);
			const float s_m2dy = warpReduceSum(g_m2dy);
			const float s_d2dx = dL_dmean2D_densify ? warpReduceSum(fabsf(g_m2dx)) : 0.0f;
			const float s_d2dy = dL_dmean2D_densify ? warpReduceSum(fabsf(g_m2dy)) : 0.0f;
			if (lane == 0)
			{
				if (s_m2dx != 0.0f) atomicAdd(&dL_dmean2D[global_id].x, s_m2dx);
				if (s_m2dy != 0.0f) atomicAdd(&dL_dmean2D[global_id].y, s_m2dy);
				if (dL_dmean2D_densify && s_d2dx != 0.0f) atomicAdd(&dL_dmean2D_densify[global_id].x, s_d2dx);
				if (dL_dmean2D_densify && s_d2dy != 0.0f) atomicAdd(&dL_dmean2D_densify[global_id].y, s_d2dy);
			}

			const float s_cx = warpReduceSum(hit ? (-0.5f * gdx * d.x * dL_dG) : 0.0f);
			const float s_cy = warpReduceSum(hit ? (-0.5f * gdx * d.y * dL_dG) : 0.0f);
			const float s_cw = warpReduceSum(hit ? (-0.5f * gdy * d.y * dL_dG) : 0.0f);
			if (lane == 0)
			{
				if (s_cx != 0.0f) atomicAdd(&dL_dconic2D[global_id].x, s_cx);
				if (s_cy != 0.0f) atomicAdd(&dL_dconic2D[global_id].y, s_cy);
				if (s_cw != 0.0f) atomicAdd(&dL_dconic2D[global_id].w, s_cw);
			}

			const float s_op_raw = warpReduceSum(hit ? (G * dL_dopa) : 0.0f);
			if (lane == 0 && s_op_raw != 0.0f)
			{
				if constexpr (HAS_KERNEL_SIZE)
				{
					const float coef = collected_coefs[j];
					atomicAdd(&(dL_dopacity[global_id]), s_op_raw * coef);
					atomicAdd(&dL_dconic2D[global_id].z, s_op_raw);
				}
				else
				{
					atomicAdd(&(dL_dopacity[global_id]), s_op_raw);
				}
			}
		}
	}
}

void BACKWARD::preprocess(
	int P, int D, int M,
	const float3* means3D,
	const int* radii,
	const float* shs,
	const bool* clamped,
	const glm::vec3* scales,
	const glm::vec4* rotations,
	const float scale_modifier,
	const float* cov3Ds,
	const float* viewmatrix,
	const float* projmatrix,
	const float focal_x, float focal_y,
	const float tan_fovx, float tan_fovy,
	const glm::vec3* campos,
	const float* dirs,
	const float3* dL_dmean2D,
	const float* dL_dconic,
	glm::vec3* dL_dmean3D,
	const float3* dL_dxyz_view,
	float* dL_dcolor,
	float* dL_ddepth,
	float* dL_dcov3D,
	float* dL_dsh,
	glm::vec3* dL_dscale,
	glm::vec4* dL_drot,
	const float4* conic_opacity,
	const float* coefs,
	const float kernel_size,
	const float4* dL_dray_planes,
	const bool return_median_depth,
	const float3* dL_dray_plane_normals,
	const bool use_analytic_normal,
	const float* sh_dc,
	const float* sh_rest,
	int M_rest,
	float* dL_dsh_dc,
	float* dL_dsh_rest)
{
	// Single fused preprocess backward kernel (cov2D + ray_plane + mean2D/depth/SH/cov3D).
	preprocessCUDA<NUM_CHANNELS> << < (P + 255) / 256, 256 >> > (
		P, D, M,
		(float3*)means3D,
		radii,
		shs,
		clamped,
		(glm::vec3*)scales,
		(glm::vec4*)rotations,
		scale_modifier,
		cov3Ds,
		viewmatrix,
		projmatrix,
		focal_x,
		focal_y,
		tan_fovx,
		tan_fovy,
		campos,
		dirs,
		(float3*)dL_dmean2D,
		dL_dconic,
		(glm::vec3*)dL_dmean3D,
		(float3*)dL_dxyz_view,
		dL_dcolor,
		dL_ddepth,
		dL_dcov3D,
		dL_dsh,
		dL_dscale,
		dL_drot,
		conic_opacity,
		coefs,
		kernel_size,
		return_median_depth ? dL_dray_planes : nullptr,
		use_analytic_normal ? dL_dray_plane_normals : nullptr,
		(return_median_depth || use_analytic_normal),
		sh_dc,
		sh_rest,
		M_rest,
		dL_dsh_dc,
		dL_dsh_rest);
}

void BACKWARD::render(
	const dim3 grid, const dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	const float* bg_color,
	const float2* means2D,
	const float3* means3D,
	const float4* conic_opacity,
	const float* colors,
	const float* depths,
	const float* normals,
	const float* objects,
	const float* dirs,
	const float* alpha,
	const float* depth,
	const float* final_Ts,
	const uint32_t* n_contrib,
	const float* dL_dpixels,
	float3* dL_dmean2D,
	float3* dL_dmean2D_densify,
	float3* dL_dxyz_view,
	float4* dL_dconic2D,
	float* dL_dopacity,
	float* dL_dcolors,
	float* dL_ddepths,
	float* dL_dnormals,
	float* dL_dobjects,
	const bool* inside,
	const float4* ray_planes,
	const float* coefs,
	const float focal_x, const float focal_y,
	const uint32_t* max_contrib,
	const float* median_t,
	const float* median_dTdt,
	const float* median_valid,
	const float* dL_dmedian_depth,
	float4* dL_dray_planes,
	const float kernel_size,
	const bool return_median_depth,
	const bool median_depth_opacity_grad,
	const bool median_depth_densify_grad,
	const float3* ray_plane_normals,
	float3* dL_dray_plane_normals,
	const bool use_analytic_normal,
	const uint32_t* sorted_tile_ids,
	const uint32_t* warp_hit_bmp,
	const uint32_t* warp_med_bwd_bmp)
{
	const dim3 launch_grid = (sorted_tile_ids != nullptr) ? dim3(grid.x * grid.y, 1, 1) : grid;

	// Overlap medianDepthBackwardCUDA with BACKWARD::renderCUDA on a dedicated non-blocking stream.
	// Both kernels only update shared gradient buffers via atomicAdd and read read-only forward state.
	static cudaStream_t s_med_bwd = nullptr;
	static cudaEvent_t ev_bwd_start = nullptr;
	static cudaEvent_t ev_med_done = nullptr;
	static int s_med_dev = -1;
	int cur_dev = 0;
	cudaGetDevice(&cur_dev);
	if (return_median_depth)
	{
		if (s_med_bwd == nullptr || s_med_dev != cur_dev)
		{
			if (s_med_bwd != nullptr) { cudaStreamDestroy(s_med_bwd); cudaEventDestroy(ev_bwd_start); cudaEventDestroy(ev_med_done); }
			cudaStreamCreateWithFlags(&s_med_bwd, cudaStreamNonBlocking);
			cudaEventCreateWithFlags(&ev_bwd_start, cudaEventDisableTiming);
			cudaEventCreateWithFlags(&ev_med_done, cudaEventDisableTiming);
			s_med_dev = cur_dev;
		}
		cudaEventRecord(ev_bwd_start, 0);
		cudaStreamWaitEvent(s_med_bwd, ev_bwd_start, 0);
		if (getFastExpFlagBwd())
		{
			medianDepthBackwardCUDA<true> << <launch_grid, block, 0, s_med_bwd >> >(
				ranges,
				point_list,
				W, H,
				means2D,
				conic_opacity,
				dirs,
				n_contrib,
				dL_dmean2D,
				dL_dmean2D_densify,
				dL_dconic2D,
				dL_dopacity,
				ray_planes,
				coefs,
				focal_x, focal_y,
				max_contrib,
				median_t,
				median_dTdt,
				median_valid,
				dL_dmedian_depth,
				dL_dray_planes,
				kernel_size,
				median_depth_opacity_grad,
				median_depth_densify_grad,
				sorted_tile_ids, warp_hit_bmp, warp_med_bwd_bmp);
		}
		else
		{
			medianDepthBackwardCUDA<false> << <launch_grid, block, 0, s_med_bwd >> >(
				ranges,
				point_list,
				W, H,
				means2D,
				conic_opacity,
				dirs,
				n_contrib,
				dL_dmean2D,
				dL_dmean2D_densify,
				dL_dconic2D,
				dL_dopacity,
				ray_planes,
				coefs,
				focal_x, focal_y,
				max_contrib,
				median_t,
				median_dTdt,
				median_valid,
				dL_dmedian_depth,
				dL_dray_planes,
				kernel_size,
				median_depth_opacity_grad,
				median_depth_densify_grad,
				sorted_tile_ids, warp_hit_bmp, warp_med_bwd_bmp);
		}
		cudaEventRecord(ev_med_done, s_med_bwd);
	}

#define RENDER_BACKWARD_CUDA_CALL(ANALYTIC_FLAG, PY_NORM_FLAG, DIRS_FLAG, OBJ_FLAG, KS_FLAG) \
	renderCUDA<NUM_CHANNELS, NUM_OBJECTS, ANALYTIC_FLAG, PY_NORM_FLAG, DIRS_FLAG, OBJ_FLAG, KS_FLAG> << <launch_grid, block >> >( \
		ranges,                                                                     \
		point_list,                                                                 \
		W, H,                                                                       \
		bg_color,                                                                   \
		means2D,                                                                    \
		means3D,                                                                    \
		conic_opacity,                                                              \
		colors,                                                                     \
		depths,                                                                     \
		normals,                                                                    \
		objects,                                                                    \
		dirs,                                                                       \
		alpha,                                                                      \
		depth,                                                                      \
		final_Ts,                                                                   \
		n_contrib,                                                                  \
		dL_dpixels,                                                                 \
		dL_dmean2D,                                                                 \
		dL_dmean2D_densify,                                                         \
		dL_dxyz_view,                                                               \
		dL_dconic2D,                                                                \
		dL_dopacity,                                                                \
		dL_dcolors,                                                                 \
		dL_ddepths,                                                                 \
		dL_dnormals,                                                                \
		dL_dobjects,                                                                \
		inside,                                                                     \
		coefs,                                                                      \
		max_contrib,                                                                \
		kernel_size,                                                                \
		ray_plane_normals,                                                          \
		dL_dray_plane_normals,                                                      \
		sorted_tile_ids, warp_hit_bmp)

	const bool has_py_normals = (!use_analytic_normal) || (normals != nullptr);
	const bool has_dirs = (dirs != nullptr);
	const bool has_objects = (objects != nullptr);
	const bool has_ks = (kernel_size > 0.0f);

	// Hot paths first (analytic normal + dirs + kernel_size==0, with/without objects).
	if (use_analytic_normal && !has_py_normals && has_dirs && !has_ks) {
		if (has_objects)
			RENDER_BACKWARD_CUDA_CALL(true, false, true, true, false);
		else
			RENDER_BACKWARD_CUDA_CALL(true, false, true, false, false);
	} else if (use_analytic_normal) {
		if (has_py_normals) {
			if (has_dirs) {
				if (has_objects) {
					if (has_ks) RENDER_BACKWARD_CUDA_CALL(true, true, true, true, true);
					else        RENDER_BACKWARD_CUDA_CALL(true, true, true, true, false);
				} else {
					if (has_ks) RENDER_BACKWARD_CUDA_CALL(true, true, true, false, true);
					else        RENDER_BACKWARD_CUDA_CALL(true, true, true, false, false);
				}
			} else {
				if (has_objects) {
					if (has_ks) RENDER_BACKWARD_CUDA_CALL(true, true, false, true, true);
					else        RENDER_BACKWARD_CUDA_CALL(true, true, false, true, false);
				} else {
					if (has_ks) RENDER_BACKWARD_CUDA_CALL(true, true, false, false, true);
					else        RENDER_BACKWARD_CUDA_CALL(true, true, false, false, false);
				}
			}
		} else {
			if (has_dirs) {
				if (has_objects) RENDER_BACKWARD_CUDA_CALL(true, false, true, true, true);
				else             RENDER_BACKWARD_CUDA_CALL(true, false, true, false, true);
			} else {
				if (has_objects) {
					if (has_ks) RENDER_BACKWARD_CUDA_CALL(true, false, false, true, true);
					else        RENDER_BACKWARD_CUDA_CALL(true, false, false, true, false);
				} else {
					if (has_ks) RENDER_BACKWARD_CUDA_CALL(true, false, false, false, true);
					else        RENDER_BACKWARD_CUDA_CALL(true, false, false, false, false);
				}
			}
		}
	} else {
		if (has_dirs) {
			if (has_objects) {
				if (has_ks) RENDER_BACKWARD_CUDA_CALL(false, true, true, true, true);
				else        RENDER_BACKWARD_CUDA_CALL(false, true, true, true, false);
			} else {
				if (has_ks) RENDER_BACKWARD_CUDA_CALL(false, true, true, false, true);
				else        RENDER_BACKWARD_CUDA_CALL(false, true, true, false, false);
			}
		} else {
			if (has_objects) {
				if (has_ks) RENDER_BACKWARD_CUDA_CALL(false, true, false, true, true);
				else        RENDER_BACKWARD_CUDA_CALL(false, true, false, true, false);
			} else {
				if (has_ks) RENDER_BACKWARD_CUDA_CALL(false, true, false, false, true);
				else        RENDER_BACKWARD_CUDA_CALL(false, true, false, false, false);
			}
		}
	}

#undef RENDER_BACKWARD_CUDA_CALL

	if (return_median_depth)
		cudaStreamWaitEvent(0, ev_med_done, 0);
}