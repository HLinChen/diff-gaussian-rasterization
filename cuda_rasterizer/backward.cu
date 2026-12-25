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
__global__ void computeCov2DCUDA(int P,
	const float3* means,
	const int* radii,
	const float* cov3Ds,
	const float h_x, float h_y,
	const float tan_fovx, float tan_fovy,
	const float kernel_size,
	const float4* conic_opacity,
	const float* coefs,
	const float* view_matrix,
	const float* dL_dconics,
	float3* dL_dmeans,
	float* dL_dcov)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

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
		dL_dcov[6 * idx + 0] = (T[0][0] * T[0][0] * dL_da + T[0][0] * T[1][0] * dL_db + T[1][0] * T[1][0] * dL_dc);
		dL_dcov[6 * idx + 3] = (T[0][1] * T[0][1] * dL_da + T[0][1] * T[1][1] * dL_db + T[1][1] * T[1][1] * dL_dc);
		dL_dcov[6 * idx + 5] = (T[0][2] * T[0][2] * dL_da + T[0][2] * T[1][2] * dL_db + T[1][2] * T[1][2] * dL_dc);

		// Gradients of loss L w.r.t. each 3D covariance matrix (Vrk) entry, 
		// given gradients w.r.t. 2D covariance matrix (off-diagonal).
		// Off-diagonal elements appear twice --> double the gradient.
		// cov2D = transpose(T) * transpose(Vrk) * T;
		dL_dcov[6 * idx + 1] = 2 * T[0][0] * T[0][1] * dL_da + (T[0][0] * T[1][1] + T[0][1] * T[1][0]) * dL_db + 2 * T[1][0] * T[1][1] * dL_dc;
		dL_dcov[6 * idx + 2] = 2 * T[0][0] * T[0][2] * dL_da + (T[0][0] * T[1][2] + T[0][2] * T[1][0]) * dL_db + 2 * T[1][0] * T[1][2] * dL_dc;
		dL_dcov[6 * idx + 4] = 2 * T[0][2] * T[0][1] * dL_da + (T[0][1] * T[1][2] + T[0][2] * T[1][1]) * dL_db + 2 * T[1][1] * T[1][2] * dL_dc;
	}
	else
	{
		for (int i = 0; i < 6; i++)
			dL_dcov[6 * idx + i] = 0;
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
	dL_dmeans[idx] = dL_dmean;
}

// ---------------------------------------------------------------------------
// Backward of the GGGS ray parameterisation  ray_plane = { px, py, tc, rsigma }
//
// Ported from GGGS' render_backward.cu::computeCov2DCUDA, restricted to the
// ray-plane terms (this repository keeps its own, untouched, computeCov2DCUDA
// for the conic path).
//
// The analytic ray-plane normal (`dL_dray_plane_normals != nullptr`) adds back
// GGGS' dL_dnJ chain (render_backward.cu:438-516); when it is nullptr the
// per-Gaussian normals come from Python and dL_dnormal == 0, hence dL_dnJ == 0
// and dL_du_nJ == dL_dv_nJ == dL_dz_nJ == 0 -- i.e. the legacy behaviour is
// recovered bit for bit.
//
// Ordering contract:
//   computeCov2DCUDA               (ASSIGNS dL_dmeans, dL_dcov)
//   computeRayPlaneBackwardCUDA    (ACCUMULATES into dL_dmeans, dL_dcov)  <-- here
//   preprocessCUDA                 (adds mean2D/depth/SH terms, and turns
//                                   dL_dcov3D into dL_dscale / dL_drot)
//
// CRITICAL: this kernel never writes dL_dmean2D or dL_dmean2D_densify.
// ---------------------------------------------------------------------------
__global__ void computeRayPlaneBackwardCUDA(int P,
	const float3* means,
	const int* radii,
	const float* cov3Ds,
	const glm::vec3* scales,
	const glm::vec4* rotations,
	const float mod,
	const float h_x, const float h_y,
	const float tan_fovx, const float tan_fovy,
	const float* view_matrix,
	const float4* dL_dray_planes,
	const float3* dL_dray_plane_normals,
	glm::vec3* dL_dmeans,
	float* dL_dcov)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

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

	// Accumulate (symmetric storage, upper triangle).  Exactly one thread owns
	// `idx` in this kernel and computeCov2DCUDA has already completed, so a
	// plain read-modify-write is safe.
	dL_dcov[6 * idx + 0] += dL_dVrk[0][0];
	dL_dcov[6 * idx + 1] += dL_dVrk[0][1] + dL_dVrk[1][0];
	dL_dcov[6 * idx + 2] += dL_dVrk[0][2] + dL_dVrk[2][0];
	dL_dcov[6 * idx + 3] += dL_dVrk[1][1];
	dL_dcov[6 * idx + 4] += dL_dVrk[1][2] + dL_dVrk[2][1];
	dL_dcov[6 * idx + 5] += dL_dVrk[2][2];

	// --- gradient w.r.t. the 3D mean -------------------------------------
	const float tz = 1.0f / t.z;
	const float tz2 = tz * tz;
	const float dL_dtx = x_grad_mul * (dL_du * tz);
	const float dL_dty = y_grad_mul * (dL_dv * tz);
	const float dL_dtz = -(x_grad_mul * dL_du * t.x + y_grad_mul * dL_dv * t.y) * tz2 + dL_dz;

	const float3 dL_dmean = transformVec4x3Transpose(
		{ dL_dtx + dL_dt.x, dL_dty + dL_dt.y, dL_dtz + dL_dt.z }, view_matrix);

	dL_dmeans[idx] += glm::vec3(dL_dmean.x, dL_dmean.y, dL_dmean.z);
}

// Backward pass for the conversion of scale and rotation to a
// 3D covariance matrix for each Gaussian.
__device__ void computeCov3D(int idx, const glm::vec3 scale, float mod, const glm::vec4 rot, const float* dL_dcov3Ds, glm::vec3* dL_dscales, glm::vec4* dL_drots)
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

	const float* dL_dcov3D = dL_dcov3Ds + 6 * idx;

	glm::vec3 dunc(dL_dcov3D[0], dL_dcov3D[3], dL_dcov3D[5]);
	glm::vec3 ounc = 0.5f * glm::vec3(dL_dcov3D[1], dL_dcov3D[2], dL_dcov3D[4]);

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

// Backward pass of the preprocessing steps, except
// for the covariance computation and inversion
// (those are handled by a previous kernel call)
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
	const float* view,
	const float* proj,
	const glm::vec3* campos,
	const float* dirs,
	const float3* dL_dmean2D,
	glm::vec3* dL_dmeans,
	const float3* dL_dxyz_view,
	float* dL_dcolor,
	float* dL_ddepth,
	float* dL_dcov3D,
	float* dL_dsh,
	glm::vec3* dL_dscale,
	glm::vec4* dL_drot,
	const float* sh_dc,
	const float* sh_rest,
	int M_rest,
	float* dL_dsh_dc,
	float* dL_dsh_rest)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	float3 m = means[idx];

	// Taking care of gradients from the screenspace points
	float4 m_hom = transformPoint4x4(m, proj);
	float m_w = 1.0f / (m_hom.w + 0.0000001f);

	// Compute loss gradient w.r.t. 3D means due to gradients of 2D means
	// from rendering procedure
	glm::vec3 dL_dmean;
	float mul1 = (proj[0] * m.x + proj[4] * m.y + proj[8] * m.z + proj[12]) * m_w * m_w;
	float mul2 = (proj[1] * m.x + proj[5] * m.y + proj[9] * m.z + proj[13]) * m_w * m_w;
	dL_dmean.x = (proj[0] * m_w - proj[3] * mul1) * dL_dmean2D[idx].x + (proj[1] * m_w - proj[3] * mul2) * dL_dmean2D[idx].y;
	dL_dmean.y = (proj[4] * m_w - proj[7] * mul1) * dL_dmean2D[idx].x + (proj[5] * m_w - proj[7] * mul2) * dL_dmean2D[idx].y;
	dL_dmean.z = (proj[8] * m_w - proj[11] * mul1) * dL_dmean2D[idx].x + (proj[9] * m_w - proj[11] * mul2) * dL_dmean2D[idx].y;

	// That's the second part of the mean gradient. Previous computation
	// of cov2D and following SH conversion also affects it.
	dL_dmeans[idx] += dL_dmean;

	// the w must be equal to 1 for view^T * [x,y,z,1]
	float3 m_view = transformPoint4x3(m, view);

	// Compute loss gradient w.r.t. 3D means due to gradients of depth
	// from rendering procedure
	glm::vec3 dL_dmean2;

	if (dirs == nullptr) {
		dL_dmean2.x = view[2] * dL_ddepth[idx];
		dL_dmean2.y = view[6] * dL_ddepth[idx];
		dL_dmean2.z = view[10] * dL_ddepth[idx];
	} else {
		dL_dmean2.x = view[0] * dL_dxyz_view[idx].x + view[1] * dL_dxyz_view[idx].y + view[2] * dL_dxyz_view[idx].z;
		dL_dmean2.y = view[4] * dL_dxyz_view[idx].x + view[5] * dL_dxyz_view[idx].y + view[6] * dL_dxyz_view[idx].z;
		dL_dmean2.z = view[8] * dL_dxyz_view[idx].x + view[9] * dL_dxyz_view[idx].y + view[10] * dL_dxyz_view[idx].z;
	}

	dL_dmeans[idx] += dL_dmean2;

	// Compute gradient updates due to computing colors from SHs
	if (shs || sh_dc)
		computeColorFromSH(idx, D, M, (glm::vec3*)means, *campos, shs, sh_dc, sh_rest, M_rest, clamped, (glm::vec3*)dL_dcolor, (glm::vec3*)dL_dmeans, (glm::vec3*)dL_dsh, (glm::vec3*)dL_dsh_dc, (glm::vec3*)dL_dsh_rest);

	// Compute gradient updates due to computing covariance from scale/rotation
	if (scales)
		computeCov3D(idx, scales[idx], scale_modifier, rotations[idx], dL_dcov3D, dL_dscale, dL_drot);
}

// float3 is three CONTIGUOUS floats, so &v.x + ch addresses channel `ch`.
__device__ __forceinline__ void atomicAddFloat3Channel(float3* base, int idx, int ch, float v)
{
	atomicAdd(&(base[idx].x) + ch, v);
}

// Backward version of the rendering procedure.
template <uint32_t C, uint32_t O, bool MEDIAN, bool ANALYTIC_NORMAL>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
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
	// --- GGGS continuous median depth -------------------------------------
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
	// --- GGGS analytic ray-plane normal -----------------------------------
	const float3* __restrict__ ray_plane_normals,
	float3* __restrict__ dL_dray_plane_normals
)
{
	// We rasterize again. Compute necessary block info.
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint32_t block_id = block.group_index().y * horizontal_blocks + block.group_index().x;
	const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	const uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x, (float)pix.y };

	const bool inside = pix.x < W&& pix.y < H;
	const uint2 range = ranges[block_id];

	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

	bool done = !inside;
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float3 collected_xyz[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
	__shared__ float collected_colors[C * BLOCK_SIZE];
	__shared__ float collected_depths[BLOCK_SIZE];
	__shared__ float collected_normals[3 * BLOCK_SIZE];
	__shared__ float collected_objects[O * BLOCK_SIZE];
	__shared__ bool collected_inside[BLOCK_SIZE];
	__shared__ float collected_coefs[BLOCK_SIZE];
	__shared__ float4 collected_ray_planes[MEDIAN ? BLOCK_SIZE : 1];
	__shared__ float3 collected_anormals[ANALYTIC_NORMAL ? BLOCK_SIZE : 1];

	// In the forward, we stored the final value for T, the
	// product of all (1 - alpha) factors. 
	const float T_final = inside ? final_Ts[pix_id] : 0;
	float T = T_final;
	const float weight_final = inside ? alpha[pix_id] : 1; // 1 ??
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
	uint32_t contributor = toDo;
	const int last_contributor = inside ? n_contrib[pix_id] : 0;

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
	float accum_normal_rec2[3] = { 0 };
	float dL_dpixel_normal[3];
	float accum_rec_obj[O] = { 0 };
	float dL_dpixel_obj[O];
	float accum_alpha_rec = 0;
	float dL_dalpha;
	float3 dir_pix;
	if (inside) {
		for (int i = 0; i < C; i++)
			dL_dpixel[i] = dL_dpixels[i * H * W + pix_id];

		dL_dpixel_depth = dL_dpixels[DEPTH_OFFSET * H * W + pix_id];
		if (NUM_DEPTH2) {
			dL_dpixel_depth1 = dL_dpixels[DEPTH2_OFFSET * H * W + pix_id];
			dL_dpixel_depth2 = dL_dpixels[(DEPTH2_OFFSET + 1) * H * W + pix_id];
		}
		for (int i = 0; i < 3; i++)
			dL_dpixel_normal[i] = dL_dpixels[(NORMAL_OFFSET + i) * H * W + pix_id];
		if (objects != nullptr) {
			for (int i = 0; i < O; i++)
				dL_dpixel_obj[i] = dL_dpixels[(OBJECT_OFFSET + i) * H * W + pix_id];
		}
		dL_dalpha = dL_dpixels[ALPHA_OFFSET * H * W + pix_id];

		if (dirs != nullptr)
		{
			dir_pix = {dirs[pix_id], dirs[H * W + pix_id], dirs[2 * H * W + pix_id]};
		}
	}

	float last_alpha = 0;
	float last_color[C] = { 0 };
	float last_depth = 0;
	float last_normal[3] = { 0 };
	float last_object[O] = { 0 };

	// Gradient of pixel coordinate w.r.t. normalized
	// screen-space viewport corrdinates (-1 to 1)
	const float ddelx_dx = 0.5 * W;
	const float ddely_dy = 0.5 * H;

	// -----------------------------------------------------------------------
	// GGGS continuous median depth - implicit differentiation of T(t_med) = 0.5
	//
	//   dL/dp = dL/dt_med * dt_med/dp = (dL/dt_med / (-dT/dt_med)) * dT/dp
	//
	// where dL/dt_med = dL/dz_med * dir_z_cam (dz_med/dt_med is constant for a
	// pixel) and dT/dp is evaluated at the *fixed* t_med.  T(t_med) == 0.5 is
	// folded into the constants (hence the 0.25 == 0.5 * 0.5 factors).
	//
	// The stochastic-solid transmittance product is ORDER INDEPENDENT, so no
	// prefix/suffix accumulation over Gaussians is required and this pass is
	// fully decoupled from the colour/depth/normal backward below.
	//
	// It writes ONLY dL_dray_planes (-> means3D / scales / rotations / cov3D),
	// dL_dconic2D and - if explicitly enabled - dL_dopacity.
	// CRITICAL INVARIANT #1: by default it NEVER writes dL_dmean2D /
	// dL_dmean2D_densify.  `median_depth_densify_grad` (default False) is the
	// one opt-in switch that restores GGGS's d(t_peak)/d(d.xy) branch for the
	// geometry-driven densification A/B test.
	// -----------------------------------------------------------------------
	if (MEDIAN)
	{
		// z_med = t_med * dir_z_cam, see the matching code in forward.cu
		float dir_z_cam;
		if (dirs != nullptr && inside)
			dir_z_cam = dir_pix.z * rnorm3df(dir_pix.x, dir_pix.y, dir_pix.z);
		else
		{
			const float2 pixnf = {
				(pixf.x - (float)(W - 1) * 0.5f) / focal_x,
				(pixf.y - (float)(H - 1) * 0.5f) / focal_y };
			dir_z_cam = rnorm3df(pixnf.x, pixnf.y, 1.0f);
		}

		float t_med = 0.0f;
		float K = 0.0f;				// dL/dt_med / (-dT/dt_med)
		bool m_valid = false;
		// Zero the gradient wherever the forward declared the median invalid,
		// and wherever the transmittance slope is degenerate.
		if (inside && median_valid[pix_id] > 0.5f)
		{
			const float neg_slope = -median_dTdt[pix_id];
			t_med = median_t[pix_id];
			if (neg_slope > MEDIAN_MIN_SLOPE && t_med > 0.0f)
			{
				K = (dL_dmedian_depth[pix_id] * dir_z_cam) / neg_slope;
				m_valid = true;
			}
		}

		const uint32_t m_max = max_contrib[block_id];
		const int m_rounds = ((int)m_max + BLOCK_SIZE - 1) / BLOCK_SIZE;
		bool m_done = !m_valid;
		int m_toDo = (int)m_max;
		uint32_t m_contrib = 0;
		for (int i = 0; i < m_rounds; i++, m_toDo -= BLOCK_SIZE)
		{
			block.sync();
			const int progress = i * BLOCK_SIZE + block.thread_rank();
			if (progress < (int)m_max)
			{
				const int coll_id = point_list[range.x + progress];
				collected_id[block.thread_rank()] = coll_id;
				collected_xy[block.thread_rank()] = points_xy_image[coll_id];
				collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
				collected_ray_planes[block.thread_rank()] = ray_planes[coll_id];
				collected_coefs[block.thread_rank()] = coefs[coll_id];
			}
			block.sync();

			for (int j = 0; !m_done && j < min(BLOCK_SIZE, m_toDo); j++)
			{
				m_contrib++;
				m_done = m_contrib >= (uint32_t)last_contributor;

				const float2 xy = collected_xy[j];
				const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
				const float4 con_o = collected_conic_opacity[j];
				const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
				if (power > 0.0f)
					continue;
				const float G = exp(power);
				const float alpha = min(0.99f, con_o.w * G);
				if (alpha < 1.0f / 255.0f)
					continue;

				const float4 rp = collected_ray_planes[j];
				const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
				const float rsigma = rp.w;
				const bool behind_peak = (t_med > t_peak);

				const float t_delta = (t_med - t_peak) * rsigma;
				const float G_exp = expf(-0.5f * t_delta * t_delta);
				const float Gt = alpha * G_exp;					// <= 0.99

				// dT/dGt at T == 0.5:  -/+ 0.25 / (1 - Gt)
				float dL_dGt = K * 0.25f / (1.0f - Gt);
				dL_dGt = behind_peak ? dL_dGt : -dL_dGt;
				dL_dGt = (rsigma > 0.0f) ? dL_dGt : 0.0f;		// degenerate: hard step

				// dT/dalpha: through Gt plus the (1 - alpha) factor which is
				// only present behind the peak.  (GGGS keys the second term on
				// `t_delta > 0`, which silently drops it for rsigma == 0; using
				// `behind_peak` keeps it exact in that degenerate case too.)
				const float dL_dalpha_m = dL_dGt * G_exp
					- K * (behind_peak ? (0.5f / (1.0f - alpha)) : 0.0f);

				const float dL_ddelta = -dL_dGt * Gt * t_delta;
				const float dL_drsigma_m = dL_ddelta * (t_med - t_peak);
				const float dL_dt_peak = -dL_ddelta * rsigma;

				const int global_id = collected_id[j];

				// t_peak = rp.x * d.x + rp.y * d.y + rp.z
				// d(t_peak)/d(d.xy) = ray_plane.xy.  GGGS folds it into
				// dL_dmean2D; ours keeps it behind `median_depth_densify_grad`
				// (default False == CRITICAL INVARIANT #1: exactly 0.0
				// contribution from dL/d(median_depth)).
				if (median_depth_densify_grad)
				{
					const float dL_ddelx_m = dL_dt_peak * rp.x * ddelx_dx;
					const float dL_ddely_m = dL_dt_peak * rp.y * ddely_dy;
					const float absx = fabsf(dL_ddelx_m);
					const float absy = fabsf(dL_ddely_m);
					// Signed channels (consumed by BACKWARD::preprocess).
					atomicAdd(&dL_dmean2D[global_id].x, dL_ddelx_m);
					atomicAdd(&dL_dmean2D[global_id].y, dL_ddely_m);
					// GGGS's abs channel |x| + |y|.
					atomicAdd(&dL_dmean2D[global_id].z, absx + absy);
					// Our densification accumulator uses per-channel abs.
					atomicAdd(&dL_dmean2D_densify[global_id].x, absx);
					atomicAdd(&dL_dmean2D_densify[global_id].y, absy);
					atomicAdd(&dL_dmean2D_densify[global_id].z, absx + absy);
				}
				atomicAdd(&dL_dray_planes[global_id].x, dL_dt_peak * d.x);
				atomicAdd(&dL_dray_planes[global_id].y, dL_dt_peak * d.y);
				atomicAdd(&dL_dray_planes[global_id].z, dL_dt_peak);
				atomicAdd(&dL_dray_planes[global_id].w, dL_drsigma_m);

				// alpha = min(0.99, conic_opacity.w * G): the 2D footprint part
				// of the gradient reaches scales / rotations via the conic.
				const float dL_dG_m = con_o.w * dL_dalpha_m;
				const float gdx = G * d.x;
				const float gdy = G * d.y;
				atomicAdd(&dL_dconic2D[global_id].x, -0.5f * gdx * d.x * dL_dG_m);
				atomicAdd(&dL_dconic2D[global_id].y, -0.5f * gdx * d.y * dL_dG_m);
				atomicAdd(&dL_dconic2D[global_id].w, -0.5f * gdy * d.y * dL_dG_m);

				// CRITICAL INVARIANT #2: the median-depth opacity gradient is
				// only accumulated when explicitly requested.
				if (median_depth_opacity_grad)
				{
					const float coef = collected_coefs[j];
					atomicAdd(&(dL_dopacity[global_id]), G * dL_dalpha_m * coef);
					if (kernel_size > 0.0f)
						atomicAdd(&dL_dconic2D[global_id].z, G * dL_dalpha_m);
				}
			}
		}
	}

	// Traverse all Gaussians
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// Load auxiliary data into shared memory, start in the BACK
		// and load them in revers order.
		block.sync();
		const int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			const int coll_id = point_list[range.y - progress - 1];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_xyz[block.thread_rank()] = points_xyz_view[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
			for (int i = 0; i < C; i++)
				collected_colors[i * BLOCK_SIZE + block.thread_rank()] = colors[coll_id * C + i];
			collected_depths[block.thread_rank()] = depths[coll_id];
			// `normals` may legitimately be null when the analytic normal is on
			// and no `normals_precomp` was supplied (see the forward).
			if (!ANALYTIC_NORMAL || normals != nullptr)
				for (int i = 0; i < 3; i++)
					collected_normals[i * BLOCK_SIZE + block.thread_rank()] = normals[coll_id * 3 + i];
			if (objects != nullptr) {
				for (int i = 0; i < O; i++)
					collected_objects[i * BLOCK_SIZE + block.thread_rank()] = objects[coll_id * O + i];
			}
			collected_inside[block.thread_rank()] = inside_gs[coll_id];
			collected_coefs[block.thread_rank()] = coefs[coll_id];
			if (ANALYTIC_NORMAL)
				collected_anormals[block.thread_rank()] = ray_plane_normals[coll_id];
		}
		block.sync();

		// Iterate over Gaussians
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current Gaussian ID. Skip, if this one
			// is behind the last contributor for this pixel.
			contributor--;
			if (contributor >= last_contributor)
				continue;

			// Compute blending values, as before.
			const float2 xy = collected_xy[j];
			const float3 xyz = collected_xyz[j];
			bool inside_g = collected_inside[j];
			const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			const float4 con_o = collected_conic_opacity[j];
			const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;

			const float G = exp(power);
			const float alpha = min(0.99f, con_o.w * G);
			if (alpha < 1.0f / 255.0f)
				continue;

			// Mirrors the forward exactly: `normal_geo` drives the ray-plane
			// depth, `normal_out` is the quantity that was alpha-blended into
			// outmap[NORMAL_OFFSET..].
			const bool py_normals = (!ANALYTIC_NORMAL) || (normals != nullptr);
			float3 normal_geo;
			float3 normal_out;
			if (ANALYTIC_NORMAL)
			{
				normal_out = collected_anormals[j];
				normal_geo = py_normals
					? float3{ collected_normals[j], collected_normals[BLOCK_SIZE + j], collected_normals[2 * BLOCK_SIZE + j] }
					: normal_out;
			}
			else
			{
				normal_geo = { collected_normals[j], collected_normals[BLOCK_SIZE + j], collected_normals[2 * BLOCK_SIZE + j] };
				normal_out = normal_geo;
			}
			const float3 normal = normal_geo;
			float c_d;
			if (dirs != nullptr) {
				c_d = intersect(xyz, normal, dir_pix);
			}
			else {
				c_d = collected_depths[j];
			}
			if (c_d < NEAR_PLANE) 
				continue;
			
			float test_T = T;
			T = T / (1.f - alpha);
			const float dchannel_dcolor = alpha * T;
			const float dchannel_ddepth = alpha * T;
			const float dchannel_dnormal = alpha * T;

			// Propagate gradients to per-Gaussian colors and keep
			// gradients w.r.t. alpha (blending factor for a Gaussian/pixel
			// pair).
			float dL_dopa = 0.0f;
			const int global_id = collected_id[j];
			for (int ch = 0; ch < C; ch++)
			{
				const float c = collected_colors[ch * BLOCK_SIZE + j];
				// Update last color (to be used in the next iteration)
				accum_rec[ch] = last_alpha * last_color[ch] + (1.f - last_alpha) * accum_rec[ch];
				last_color[ch] = c;

				const float dL_dchannel = dL_dpixel[ch];
				dL_dopa += (c - accum_rec[ch]) * dL_dchannel;
				// Update the gradients w.r.t. color of the Gaussian. 
				// Atomic, since this pixel is just one of potentially
				// many that were affected by this Gaussian.
				atomicAdd(&(dL_dcolors[global_id * C + ch]), dchannel_dcolor * dL_dchannel);
			}
			
			if (inside_g) {
				// Propagate gradients from pixel depth to opacity
				accum_depth_rec = last_alpha * last_depth + (1.f - last_alpha) * accum_depth_rec;
				accum_depth_rec2 = last_alpha + (1.f - last_alpha) * accum_depth_rec2;
				// dL_dopa += (c_d - accum_depth_rec) * dL_dpixel_depth;
				// float dL_dd_j = dchannel_ddepth * dL_dpixel_depth;
				// mean depth: D the rendered depth; B final_weight
				dL_dopa += (((c_d - accum_depth_rec) - depth_final * (1 - accum_depth_rec2)) / weight_final) * dL_dpixel_depth;
				float dL_dd_j = (dchannel_ddepth / weight_final) * dL_dpixel_depth;


				if (NUM_DEPTH2) {
					const float depth_ndc = (FAR_PLANE * c_d - FAR_PLANE * NEAR_PLANE) / ((FAR_PLANE - NEAR_PLANE) * c_d);
					float dmax_t_dd = (FAR_PLANE * NEAR_PLANE) / ((FAR_PLANE - NEAR_PLANE) * c_d * c_d);

					// ndc depth D1
					dL_dd_j += dchannel_ddepth * dmax_t_dd * dL_dpixel_depth1;

					// ndc depth ** 2 D2
					dL_dd_j += 2.0f * dchannel_ddepth * depth_ndc * dmax_t_dd * dL_dpixel_depth2;


					#if DETACH_WEIGHT
						// dL_dopa += 0.f;
						;
					#else
						// if not detached weight, sometimes 
						// it will bia toward creating extragated Gaussians near front
						// detach weight
						accum_depth1_rec = last_alpha * depth_ndc + (1.f - last_alpha) * accum_depth1_rec;
						dL_dopa += (c_d - accum_depth1_rec) * dL_dpixel_depth1;
						
						accum_depth2_rec = last_alpha * depth_ndc * depth_ndc + (1.f - last_alpha) * accum_depth2_rec;
						dL_dopa += (c_d - accum_depth2_rec) * dL_dpixel_depth2;
					#endif
				}


				if (NUM_DIST) {
					// NDC mapping is taken from 2DGS paper, please check here https://arxiv.org/pdf/2403.17888.pdf
					const float depth_ndc = (FAR_PLANE * c_d - FAR_PLANE * NEAR_PLANE) / ((FAR_PLANE - NEAR_PLANE) * c_d);
					
					float dmax_t_dd = (FAR_PLANE * NEAR_PLANE) / ((FAR_PLANE - NEAR_PLANE) * c_d * c_d);
					

					// gradient for the distoration loss is taken from 2DGS paper, please check https://arxiv.org/pdf/2403.17888.pdf

					dL_dd_j += 2.0f * (T * alpha) * (depth_ndc * final_A - final_D) * dL_dreg * dmax_t_dd;

					float dL_dweight = 0.0f;
					#if DETACH_WEIGHT 
						// if not detached weight, sometimes 
						// it will bia toward creating extragated 2D Gaussians near front
						// detach weight
						dL_dweight = 0.f;
					#else
						// dL_dweight += (final_D2 + m_d * m_d * final_A - 2 * m_d * final_D) * dL_dreg;

						// one_div_square_one_minus_T is from the normalization of distoration_2
						// const float one_div_square_one_minus_T = 1.f / ((1.f - T_final) * (1.f - T_final));
						dL_dweight += (final_D2 + depth_ndc * depth_ndc * final_A - 2 * depth_ndc * final_D) * dL_dreg; // * one_div_square_one_minus_T;
						//TODO normalization of one_div_square_one_minus_T is missing
						// from dL_done_minus_T since 1-T is  sum over weight;
						// dL_dweight += dL_done_minus_T;

						// only positive alpha gradient is considered
						// dL_dalpha += max(0.0f, dL_dweight - last_dL_dT);
						dL_dalpha += dL_dweight - last_dL_dT;
						// propagate the current weight W_{i} to next weight W_{i-1}
						last_dL_dT = dL_dweight * alpha + (1 - alpha) * last_dL_dT;
					#endif
				}
				

				float pro_dot;
				float3 dL_dnormal_depth;
				float3 dL_dxyz_view_single;
				if (dirs != nullptr) {
					pro_dot = dot(normal, dir_pix);
					dL_dnormal_depth = dL_dd_j * dir_pix.z * (pro_dot * xyz - dir_pix * (dot(normal, xyz))) / (pro_dot * pro_dot);
					dL_dxyz_view_single = dL_dd_j * dir_pix.z * normal / pro_dot;
					atomicAdd(&(dL_dxyz_view[global_id].x), dL_dxyz_view_single.x);
					atomicAdd(&(dL_dxyz_view[global_id].y), dL_dxyz_view_single.y);
					atomicAdd(&(dL_dxyz_view[global_id].z), dL_dxyz_view_single.z);
				} else {
					atomicAdd(&(dL_ddepths[global_id]), dL_dd_j);
				}

				// Propagate gradients from pixel normal to opacity
				for (int ch = 0; ch < 3; ch++)
				{
					// The BLENDED normal (== the Python one unless the analytic
					// ray-plane normal is enabled).
					const float n = index(normal_out, ch);
					// Update last normal (to be used in the next iteration)
					accum_normal_rec[ch] = last_alpha * last_normal[ch] + (1.f - last_alpha) * accum_normal_rec[ch];
					accum_normal_rec2[ch] = last_alpha + (1.f - last_alpha) * accum_normal_rec2[ch];
					last_normal[ch] = n;

					const float dL_dchannel = dL_dpixel_normal[ch];
					// dL_dopa += (n - accum_normal_rec[ch]) * dL_dchannel;
					dL_dopa += (((n - accum_normal_rec[ch]) - last_normal[ch] * (1 - accum_normal_rec2[ch])) / weight_final) * dL_dchannel;
					// Update the gradients w.r.t. normal of the Gaussian.
					// Atomic, since this pixel is just one of potentially
					// many that were affected by this Gaussian.
					// atomicAdd(&(dL_dnormals[global_id * 3 + ch]), dchannel_dnormal * dL_dchannel);
					const float dL_dn_blend = (dchannel_dnormal / weight_final) * dL_dchannel;
					if (ANALYTIC_NORMAL)
						// -> computeRayPlaneBackwardCUDA -> means3D / scales / rotations.
						atomicAddFloat3Channel(dL_dray_plane_normals, global_id, ch, dL_dn_blend);
					else
						atomicAdd(&(dL_dnormals[global_id * 3 + ch]), dL_dn_blend);
					if (dirs != nullptr)
					{
						// The ray-plane DEPTH gradient always follows whichever
						// normal the forward's intersect() actually used.
						if (py_normals)
							atomicAdd(&(dL_dnormals[global_id * 3 + ch]), index(dL_dnormal_depth, ch));
						else
							atomicAddFloat3Channel(dL_dray_plane_normals, global_id, ch, index(dL_dnormal_depth, ch));
					}
				}
			}

			if (objects != nullptr) {
				for (int ch = 0; ch < O; ch++)
				{
					const float o = collected_objects[ch * BLOCK_SIZE + j];
					accum_rec_obj[ch] = last_alpha * last_object[ch] + (1.f - last_alpha) * accum_rec_obj[ch];
					last_object[ch] = o;

					const float dL_dchannel_obj = dL_dpixel_obj[ch];
					dL_dalpha += (o - accum_rec_obj[ch]) * dL_dchannel_obj;

					atomicAdd(&(dL_dobjects[global_id * O + ch]), dchannel_dcolor * dL_dchannel_obj);
				}
			}

			// Propagate gradients from pixel alpha (weights_sum) to opacity
			accum_alpha_rec = last_alpha + (1.f - last_alpha) * accum_alpha_rec;
			dL_dopa += (1 - accum_alpha_rec) * dL_dalpha; //- (alpha - accum_alpha_rec) * dL_dalpha;

			dL_dopa *= T;
			// Update last alpha (to be used in the next iteration)
			last_alpha = alpha;
			last_depth = c_d;

			// Account for fact that alpha also influences how much of
			// the background color is added if nothing left to blend
			float bg_dot_dpixel = 0;
			for (int i = 0; i < C; i++)
				bg_dot_dpixel += bg_color[i] * dL_dpixel[i];
			dL_dopa += (-T_final / (1.f - alpha)) * bg_dot_dpixel;


			// Helpful reusable temporary variables
			const float dL_dG = con_o.w * dL_dopa;
			const float gdx = G * d.x;
			const float gdy = G * d.y;
			const float dG_ddelx = -gdx * con_o.x - gdy * con_o.y;
			const float dG_ddely = -gdy * con_o.z - gdx * con_o.y;

			// Update gradients w.r.t. 2D mean position of the Gaussian
			atomicAdd(&dL_dmean2D[global_id].x, dL_dG * dG_ddelx * ddelx_dx);
			atomicAdd(&dL_dmean2D[global_id].y, dL_dG * dG_ddely * ddely_dy);
			// Update gradients for densification: have problem
			atomicAdd(&dL_dmean2D_densify[global_id].x, fabsf(dL_dG * dG_ddelx * ddelx_dx));
			atomicAdd(&dL_dmean2D_densify[global_id].y, fabsf(dL_dG * dG_ddely * ddely_dy));

			// Update gradients w.r.t. 2D covariance (2x2 matrix, symmetric)
			atomicAdd(&dL_dconic2D[global_id].x, -0.5f * gdx * d.x * dL_dG);
			atomicAdd(&dL_dconic2D[global_id].y, -0.5f * gdx * d.y * dL_dG);
			atomicAdd(&dL_dconic2D[global_id].w, -0.5f * gdy * d.y * dL_dG);

			// Update gradients w.r.t. opacity of the Gaussian.
			// conic_opacity.w == opacity * coef, and coef == 1.0f exactly when
			// kernel_size == 0, so this stays bitwise identical to the legacy
			// `atomicAdd(..., G * dL_dopa)` for the default configuration.
			const float coef = collected_coefs[j];
			atomicAdd(&(dL_dopacity[global_id]), G * dL_dopa * coef);
			// Raw dL/d(conic_opacity.w); only needed by the Mip-Splatting
			// opacity-compensation gradient in computeCov2DCUDA.
			if (kernel_size > 0.0f)
				atomicAdd(&dL_dconic2D[global_id].z, G * dL_dopa);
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
	// Propagate gradients for the path of 2D conic matrix computation.
	// Somewhat long, thus it is its own kernel rather than being part of
	// "preprocess". When done, loss gradient w.r.t. 3D means has been
	// modified and gradient w.r.t. 3D covariance matrix has been computed.
	computeCov2DCUDA << <(P + 255) / 256, 256 >> > (
		P,
		means3D,
		radii,
		cov3Ds,
		focal_x,
		focal_y,
		tan_fovx,
		tan_fovy,
		kernel_size,
		conic_opacity,
		coefs,
		viewmatrix,
		dL_dconic,
		(float3*)dL_dmean3D,
		dL_dcov3D);

	// GGGS continuous median depth / analytic ray-plane normal: fold
	// dL/d(ray_plane) and dL/d(ray-plane normal) into dL/d(mean3D) and
	// dL/d(cov3D).  MUST sit between computeCov2DCUDA (which *assigns*) and
	// preprocessCUDA (whose computeCov3D consumes dL_dcov3D).
	if (return_median_depth || use_analytic_normal)
		computeRayPlaneBackwardCUDA << <(P + 255) / 256, 256 >> > (
			P,
			means3D,
			radii,
			cov3Ds,
			scales,
			rotations,
			scale_modifier,
			focal_x,
			focal_y,
			tan_fovx,
			tan_fovy,
			viewmatrix,
			return_median_depth ? dL_dray_planes : nullptr,
			use_analytic_normal ? dL_dray_plane_normals : nullptr,
			dL_dmean3D,
			dL_dcov3D);

	// Propagate gradients for remaining steps: finish 3D mean gradients,
	// propagate color gradients to SH (if desireD), propagate 3D covariance
	// matrix gradients to scale and rotation.
	preprocessCUDA<NUM_CHANNELS> << < (P + 255) / 256, 256 >> > (
		P, D, M,
		(float3*)means3D,
		radii,
		shs,
		clamped,
		(glm::vec3*)scales,
		(glm::vec4*)rotations,
		scale_modifier,
		viewmatrix,
		projmatrix,
		campos,
		dirs,
		(float3*)dL_dmean2D,
		(glm::vec3*)dL_dmean3D,
		(float3*)dL_dxyz_view,
		dL_dcolor,
		dL_ddepth,
		dL_dcov3D,
		dL_dsh,
		dL_dscale,
		dL_drot,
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
	const bool use_analytic_normal)
{
#define RENDER_BACKWARD_CUDA_CALL(MEDIAN_FLAG, ANALYTIC_FLAG)                               \
	renderCUDA<NUM_CHANNELS, NUM_OBJECTS, MEDIAN_FLAG, ANALYTIC_FLAG> << <grid, block >> >( \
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
		ray_planes,                                                                 \
		coefs,                                                                      \
		focal_x, focal_y,                                                           \
		max_contrib,                                                                \
		median_t,                                                                   \
		median_dTdt,                                                                \
		median_valid,                                                               \
		dL_dmedian_depth,                                                           \
		dL_dray_planes,                                                             \
		kernel_size,                                                                \
		median_depth_opacity_grad,                                                  \
		median_depth_densify_grad,                                                  \
		ray_plane_normals,                                                          \
		dL_dray_plane_normals)

	if (return_median_depth)
	{
		if (use_analytic_normal)
			RENDER_BACKWARD_CUDA_CALL(true, true);
		else
			RENDER_BACKWARD_CUDA_CALL(true, false);
	}
	else
	{
		if (use_analytic_normal)
			RENDER_BACKWARD_CUDA_CALL(false, true);
		else
			RENDER_BACKWARD_CUDA_CALL(false, false);
	}

#undef RENDER_BACKWARD_CUDA_CALL
}