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

#include "forward.h"
#include "auxiliary.h"
#include "config.h"
#include "ray_plane.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

// Forward method for converting the input spherical harmonics
// coefficients of each Gaussian to a simple RGB color.
__device__ glm::vec3 computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* shs, bool* clamped)
{
	// The implementation is loosely based on code for 
	// "Differentiable Point-Based Radiance Fields for 
	// Efficient View Synthesis" by Zhang et al. (2022)
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;
	glm::vec3 result = SH_C0 * sh[0];

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result - SH_C1 * y * sh[1] + SH_C1 * z * sh[2] - SH_C1 * x * sh[3];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * sh[4] +
				SH_C2[1] * yz * sh[5] +
				SH_C2[2] * (2.0f * zz - xx - yy) * sh[6] +
				SH_C2[3] * xz * sh[7] +
				SH_C2[4] * (xx - yy) * sh[8];

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * sh[9] +
					SH_C3[1] * xy * z * sh[10] +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[11] +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[12] +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[13] +
					SH_C3[5] * z * (xx - yy) * sh[14] +
					SH_C3[6] * x * (xx - 3.0f * yy) * sh[15];
			}
		}
	}
	result += 0.5f;

	// RGB colors are clamped to positive values. If values are
	// clamped, we need to keep track of this for the backward pass.
	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

// Forward version of 2D covariance matrix computation
//
// `kernel_size == 0` (default) reproduces the original 3DGS low-pass filter
// (+0.3 on the diagonal) and returns coef == 1.0f exactly, i.e. the legacy
// behaviour is bit-for-bit preserved.
// `kernel_size > 0` switches to the Mip-Splatting / GGGS 2D dilation: the
// diagonal is inflated by `kernel_size` and the opacity is rescaled by
// coef = sqrt(det(Sigma) / det(Sigma + kernel_size * I)) so that the total
// integrated opacity of the splat is preserved.
__device__ float3 computeCov2D(const float3& mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy, const float kernel_size, const float* cov3D, const float* viewmatrix, float& coef)
{
	// The following models the steps outlined by equations 29
	// and 31 in "EWA Splatting" (Zwicker et al., 2002). 
	// Additionally considers aspect / scaling of viewport.
	// Transposes used to account for row-/column-major conventions.
	float3 t = transformPoint4x3(mean, viewmatrix);

	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	const float txtz = t.x / t.z;
	const float tytz = t.y / t.z;
	t.x = min(limx, max(-limx, txtz)) * t.z;
	t.y = min(limy, max(-limy, tytz)) * t.z;

	glm::mat3 J = glm::mat3(
		focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
		0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
		0, 0, 0);

	glm::mat3 W = glm::mat3(
		viewmatrix[0], viewmatrix[4], viewmatrix[8],
		viewmatrix[1], viewmatrix[5], viewmatrix[9],
		viewmatrix[2], viewmatrix[6], viewmatrix[10]);

	glm::mat3 T = W * J;

	glm::mat3 Vrk = glm::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	glm::mat3 cov = glm::transpose(T) * glm::transpose(Vrk) * T;

	if (kernel_size > 0.0f)
	{
		// Mip-Splatting style dilation with opacity compensation (as in GGGS).
		const float det_0 = fmaxf(1e-6f, cov[0][0] * cov[1][1] - cov[0][1] * cov[0][1]);
		const float det_1 = fmaxf(1e-6f, (cov[0][0] + kernel_size) * (cov[1][1] + kernel_size) - cov[0][1] * cov[0][1]);
		coef = sqrtf(det_0 / det_1);
		cov[0][0] += kernel_size;
		cov[1][1] += kernel_size;
	}
	else
	{
		// Apply low-pass filter: every Gaussian should be at least
		// one pixel wide/high. Discard 3rd row and column.
		coef = 1.0f;
		cov[0][0] += 0.3f;
		cov[1][1] += 0.3f;
	}
	return { float(cov[0][0]), float(cov[0][1]), float(cov[1][1]) };
}

// Forward method for converting scale and rotation properties of each
// Gaussian to a 3D covariance matrix in world space. Also takes care
// of quaternion normalization.
__device__ void computeCov3D(const glm::vec3 scale, float mod, const glm::vec4 rot, float* cov3D)
{
	// Create scaling matrix
	glm::mat3 S = glm::mat3(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;

	// Normalize quaternion to get valid rotation
	glm::vec4 q = rot;// / glm::length(rot);
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	// Compute rotation matrix from quaternion
	glm::mat3 R = glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	glm::mat3 M = S * R;

	// Compute 3D world covariance matrix Sigma
	glm::mat3 Sigma = glm::transpose(M) * M;

	// Covariance is symmetric, only store upper right
	cov3D[0] = Sigma[0][0];
	cov3D[1] = Sigma[0][1];
	cov3D[2] = Sigma[0][2];
	cov3D[3] = Sigma[1][1];
	cov3D[4] = Sigma[1][2];
	cov3D[5] = Sigma[2][2];
}

// Perform initial steps for each Gaussian prior to rasterization.
template<int C>
__global__ void preprocessCUDA(int P, int D, int M,
	const float* orig_points,
	const glm::vec3* scales,
	const float scale_modifier,
	const glm::vec4* rotations,
	const float* opacities,
	const float* shs,
	bool* clamped,
	const float* cov3D_precomp,
	const float* colors_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const glm::vec3* cam_pos,
	const int W, int H,
	const float tan_fovx, float tan_fovy,
	const float focal_x, float focal_y,
	const float kernel_size,
	int* radii,
	float2* points_xy_image,
	float3* pints_xyz_view,
	float* depths,
	float* cov3Ds,
	float* rgb,
	float4* conic_opacity,
	float* coefs,
	float4* ray_planes,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	auto idx = cg::this_grid().thread_rank(); // global index
	if (idx >= P)
		return;

	// Initialize radius and touched tiles to 0. If this isn't changed,
	// this Gaussian will not be processed further.
	radii[idx] = 0; // bounding box radius
	tiles_touched[idx] = 0;
	coefs[idx] = 1.0f;

	// Perform near culling, quit if outside.
	float3 p_view;
	if (!in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view))
		return;

	// Transform point by projecting
	float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.0f / (p_hom.w + 0.0000001f);
	float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };

	// If 3D covariance matrix is precomputed, use it, otherwise compute
	// from scaling and rotation parameters. 
	const float* cov3D;
	if (cov3D_precomp != nullptr)
	{
		cov3D = cov3D_precomp + idx * 6;
	}
	else
	{
		computeCov3D(scales[idx], scale_modifier, rotations[idx], cov3Ds + idx * 6);
		cov3D = cov3Ds + idx * 6;
	}

	// Compute 2D screen-space covariance matrix
	float coef;
	float3 cov = computeCov2D(p_orig, focal_x, focal_y, tan_fovx, tan_fovy, kernel_size, cov3D, viewmatrix, coef);

	// Invert covariance (EWA algorithm)
	float det = (cov.x * cov.z - cov.y * cov.y);
	if (det == 0.0f)
		return;
	float det_inv = 1.f / det;
	float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };

	// Compute extent in screen space (by finding eigenvalues of
	// 2D covariance matrix). Use extent to compute a bounding rectangle
	// of screen-space tiles that this Gaussian overlaps with. Quit if
	// rectangle covers 0 tiles. 
	float mid = 0.5f * (cov.x + cov.z);
	float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
	float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
	float my_radius = ceil(3.f * sqrt(max(lambda1, lambda2)));
	float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };
	uint2 rect_min, rect_max;
	getRect(point_image, my_radius, rect_min, rect_max, grid);
	if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
		return;

	// If colors have been precomputed, use them, otherwise convert
	// spherical harmonics coefficients to RGB color.
	if (colors_precomp == nullptr)
	{
		glm::vec3 result = computeColorFromSH(idx, D, M, (glm::vec3*)orig_points, *cam_pos, shs, clamped);
		rgb[idx * C + 0] = result.x;
		rgb[idx * C + 1] = result.y;
		rgb[idx * C + 2] = result.z;
	}

	// GGGS stochastic-solid ray parameterisation (only needed for the optional
	// continuous median depth; `ray_planes == nullptr` keeps this free).
	if (ray_planes != nullptr)
	{
		float4 ray_plane;
		computeRayPlane(
			p_orig, focal_x, focal_y, tan_fovx, tan_fovy,
			cov3D, viewmatrix,
			(scales != nullptr && rotations != nullptr) ? (const glm::vec3*)(scales + idx) : nullptr,
			(scales != nullptr && rotations != nullptr) ? (const glm::vec4*)(rotations + idx) : nullptr,
			scale_modifier,
			ray_plane);
		ray_planes[idx] = ray_plane;
	}

	// Store some useful helper data for the next steps.
	depths[idx] = p_view.z;
	pints_xyz_view[idx] = p_view;
	radii[idx] = my_radius;
	points_xy_image[idx] = point_image;
	// Inverse 2D covariance and opacity neatly pack into one float4.
	// coef == 1.0f exactly when kernel_size == 0, so this is bitwise identical
	// to the legacy `opacities[idx]`.
	conic_opacity[idx] = { conic.x, conic.y, conic.z, opacities[idx] * coef };
	coefs[idx] = coef;
	tiles_touched[idx] = (rect_max.y - rect_min.y) * (rect_max.x - rect_min.x);
}

// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching 
// and rasterizing data.
template <uint32_t CHANNELS, uint32_t OBJECTS, bool MEDIAN>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,															// 排序后的3D gaussian的id列表
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float3* __restrict__ points_xyz_view,
	const float* __restrict__ features,
	const float* __restrict__ depths,
	const float* __restrict__ normals,
	const float* __restrict__ obj_features,
	const float* __restrict__ dirs,
	const float4* __restrict__ conic_opacity,
	const float4* __restrict__ ray_planes,
	const float focal_x, const float focal_y,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	uint32_t* __restrict__ max_contrib,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	float* __restrict__ out_median_depth,
	float* __restrict__ out_median_valid,
	float* __restrict__ median_t_buf,
	float* __restrict__ median_dTdt_buf,
	const bool* __restrict__ inside_gs)
{
	// grid block thread; 一个block对应一个tile，一个thread对应一个pixel
	// cuda 并行: 一个block处理一个tile，整个屏幕/图片被划分成多个tile。每个block是16x16的
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;											// 水平有多少个block
	uint32_t block_id = block.group_index().y * horizontal_blocks + block.group_index().x;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };				// 这个block/tile 起始的pixel位置
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };						// 这个block/tile 终止的pixel位置
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };				// 当前thread处理的pixel位置
	uint32_t pix_id = W * pix.y + pix.x;																// 当前thread处理的pixel的id
	float2 pixf = { (float)pix.x, (float)pix.y };														// 当前thread处理的pixel的位置

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W&& pix.y < H;																// 当前thread处理的pixel是否在图片范围内
	// Done threads can help with fetching, but don't rasterize
	bool done = !inside;

	float3 dir_pix;
	if (dirs != nullptr && inside)
	{
		dir_pix = {dirs[pix_id], dirs[H * W + pix_id], dirs[2 * H * W + pix_id]};
	}

	// z-component of the UNIT camera-space ray for this pixel.  The continuous
	// median is solved for the euclidean ray parameter t, so camera-z depth is
	//      z_med = t_med * dir_z_cam
	// which is exactly the convention of outmap[3:4] (auxiliary.h::intersect
	// returns `t * d.z`).  Normalising `dirs` here makes the conversion correct
	// for both a unit `dirs` and an unnormalised pinhole ray (x_cam, y_cam, 1).
	float dir_z_cam = 1.0f;
	if (MEDIAN)
	{
		if (dirs != nullptr && inside)
			dir_z_cam = dir_pix.z * rnorm3df(dir_pix.x, dir_pix.y, dir_pix.z);
		else
		{
			const float2 pixnf = {
				(pixf.x - (float)(W - 1) * 0.5f) / focal_x,
				(pixf.y - (float)(H - 1) * 0.5f) / focal_y };
			dir_z_cam = rnorm3df(pixnf.x, pixnf.y, 1.0f);
		}
	}

	// Load start/end range of IDs to process in bit sorted list.
	// 当前处理的tile对应的3D gaussian的起始id和结束id
	uint2 range = ranges[block_id];																		// 当前处理的tile对应的3D gaussian的起始id和结束id
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);								// 处理多少轮，每轮处理一个block_size的3D gaussian;
	int toDo = range.y - range.x;																		// 当前处理的tile对应的3D gaussian的个数

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float3 collected_xyz[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
	__shared__ bool collected_inside[BLOCK_SIZE];
	__shared__ float4 collected_ray_planes[MEDIAN ? BLOCK_SIZE : 1];

	// Initialize helper variables
	float T = 1.0f;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };
	// float weight = 0;
	float weight = 1e-10f;
	float D = 0;
	float N[3] = { 0 };
	float O[OBJECTS] = { 0 };	//rendered object

	// Discrete median depth (euclidean t of the last Gaussian entered with
	// T > 0.5); used only to centre the continuous median search bracket.
	float mDepthinit = 0.0f;

	// distortion loss
	float dist1 = {0};
	float dist2 = {0};
	float distortion = {0};

	// Iterate over batches until all done or range is complete
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// End if entire block votes that it is done rasterizing
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Collectively fetch per-Gaussian data from global to shared
		int progress = i * BLOCK_SIZE + block.thread_rank();											
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_xyz[block.thread_rank()] = points_xyz_view[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
			collected_inside[block.thread_rank()] = inside_gs[coll_id];
			if (MEDIAN)
				collected_ray_planes[block.thread_rank()] = ray_planes[coll_id];
		}
		block.sync();

		// Iterate over current batch
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current position in range
			contributor++;

			// Resample using conic matrix (cf. "Surface 
			// Splatting" by Zwicker et al., 2001)
			float2 xy = collected_xy[j];
			float3 xyz = collected_xyz[j];
			bool inside_g = collected_inside[j];
			float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			float4 con_o = collected_conic_opacity[j];
			float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;

			float3 normal = {normals[collected_id[j] * 3], normals[collected_id[j] * 3 + 1], normals[collected_id[j] * 3 + 2]};
			float depth;
			if (dirs != nullptr) {
				depth = intersect(xyz, normal, dir_pix);
			}
			else {
				depth = depths[collected_id[j]];
			}
			if (depth <= NEAR_PLANE)
				continue;

			// Eq. (2) from 3D Gaussian splatting paper.
			// Obtain alpha by multiplying with Gaussian opacity
			// and its exponential falloff from mean.
			// Avoid numerical instabilities (see paper appendix). 
			float alpha = min(0.99f, con_o.w * exp(power));
			if (alpha < 1.0f / 255.0f)
				continue;
			float test_T = T * (1 - alpha);
			if (test_T < 0.0001f)
			{
				done = true;
				continue;
			}
			float w = alpha * T;

			if (NUM_DIST){
				// NDC mapping is taken from 2DGS paper, please check here https://arxiv.org/pdf/2403.17888.pdf
				// const float max_t = depth;
				const float depth_ndc = (FAR_PLANE * depth - FAR_PLANE * NEAR_PLANE) / ((FAR_PLANE - NEAR_PLANE) * depth);
				
				// distortion loss is taken from 2DGS paper, please check https://arxiv.org/pdf/2403.17888.pdf
				float A = 1-T;
				float error = depth_ndc * depth_ndc * A + dist2 - 2 * depth_ndc * dist1;
				distortion += error * w;

				dist1 += depth_ndc * w;
				dist2 += depth_ndc * depth_ndc * w;
			}

			// Eq. (3) from 3D Gaussian splatting paper.
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += features[collected_id[j] * CHANNELS + ch] * w;

			if (obj_features != nullptr) {
				for (int ch = 0; ch < OBJECTS; ch++){
					O[ch] += obj_features[collected_id[j] * OBJECTS + ch] * w;}
			}
			weight += w;

			if (inside_g){
				D += depth * w;
				if (NUM_DEPTH2) {
					const float depth_ndc = (FAR_PLANE * depth - FAR_PLANE * NEAR_PLANE) / ((FAR_PLANE - NEAR_PLANE) * depth);
					dist1 += depth_ndc * w;
					dist2 += depth_ndc * depth_ndc * w;
				}

				for (int ch = 0; ch < 3; ch++)
					N[ch] += index(normal, ch) * w;
			}

			if (MEDIAN)
			{
				// Discrete median initialisation: remember the ray-plane depth
				// of the last Gaussian entered while the (pre-update)
				// transmittance is still above 0.5.
				const float4 rp = collected_ray_planes[j];
				const float t_peak_i = rp.x * d.x + rp.y * d.y + rp.z;
				mDepthinit = (T > 0.5f) ? t_peak_i : mDepthinit;
			}

			T = test_T;

			// Keep track of last range entry to update this
			// pixel.
			last_contributor = contributor;
		}
	}

	// -----------------------------------------------------------------------
	// GGGS stochastic-solid continuous median depth.
	//
	// Solve T(t_med) = 0.5 for the smooth transmittance
	//      T(t) = prod_i f_i(t)      (see ray_plane.h)
	// by bracketing: MEDIAN_SPLIT_ITERATIONS rounds of an MEDIAN_SPLIT-way
	// subdivision of [mDepthinit - R, mDepthinit + R], followed by one linear
	// interpolation inside the final (tiny) bracket.  A last sweep evaluates
	// dT/dt analytically at t_med; that slope is cached for the implicit
	// differentiation performed by the backward pass.
	//
	// NOTE: unlike the main blending loop above, this pass does NOT apply the
	// `depth <= NEAR_PLANE` rejection (which is based on the *precomputed*
	// per-Gaussian normals), because the GGGS transmittance is defined purely
	// in terms of the ray-plane parameterisation.  The two Gaussian sets can
	// therefore differ for grazing-angle splats; `in_range` below uses the
	// main-loop transmittance only as a conservative "is this ray opaque"
	// pre-gate, the actual bracket test is done on T(t) itself.
	// -----------------------------------------------------------------------
	float t_med = 0.0f;
	float dTdt = 0.0f;
	bool median_ok = false;
	if (MEDIAN)
	{
		// Block-wide maximum of last_contributor so that every thread of the
		// tile walks the same (minimal) prefix of the sorted list.
		__shared__ uint32_t s_block_max;
		if (block.thread_rank() == 0)
			s_block_max = 0;
		block.sync();
		atomicMax(&s_block_max, last_contributor);
		block.sync();
		const uint32_t max_contributor = s_block_max;
		if (block.thread_rank() == 0)
			max_contrib[block_id] = max_contributor;

		const int m_rounds = ((int)max_contributor + BLOCK_SIZE - 1) / BLOCK_SIZE;

		float depth_min = fmaxf(mDepthinit - MEDIAN_SAMPLE_RANGE, 0.f);
		float depth_max = fmaxf(mDepthinit + MEDIAN_SAMPLE_RANGE, 0.f);
		bool in_range = inside && (T <= MEDIAN_MIN_TRANSMITTANCE) && (last_contributor > 0);

		float T_lo = 1.0f;
		float T_hi = 1.0f;
		float T_p[MEDIAN_SPLIT + 1];

		for (int it = 0; it < MEDIAN_SPLIT_ITERATIONS; it++)
		{
			#pragma unroll
			for (int s = 0; s <= MEDIAN_SPLIT; s++)
				T_p[s] = 1.0f;

			const float interval = (depth_max - depth_min) * (1.0f / (float)MEDIAN_SPLIT);

			bool m_done = !in_range;
			int m_toDo = (int)max_contributor;
			uint32_t m_contrib = 0;
			for (int i = 0; i < m_rounds; i++, m_toDo -= BLOCK_SIZE)
			{
				block.sync();
				const int progress = i * BLOCK_SIZE + block.thread_rank();
				if (progress < (int)max_contributor)
				{
					const int coll_id = point_list[range.x + progress];
					collected_xy[block.thread_rank()] = points_xy_image[coll_id];
					collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
					collected_ray_planes[block.thread_rank()] = ray_planes[coll_id];
				}
				block.sync();

				for (int j = 0; !m_done && j < min(BLOCK_SIZE, m_toDo); j++)
				{
					m_contrib++;
					m_done = m_contrib >= last_contributor;

					const float2 xy = collected_xy[j];
					const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
					const float4 con_o = collected_conic_opacity[j];
					const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
					if (power > 0.0f)
						continue;
					const float alpha = min(0.99f, con_o.w * exp(power));
					if (alpha < 1.0f / 255.0f)
						continue;

					const float4 rp = collected_ray_planes[j];
					const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
					const float rsigma = rp.w;

					#pragma unroll
					for (int s = 0; s <= MEDIAN_SPLIT; s++)
					{
						const float ts = depth_min + interval * s;
						T_p[s] *= stochasticSolidFactor(ts, t_peak, rsigma, alpha);
					}
				}
			}

			if (it == 0)
			{
				// T is monotonically decreasing, so a median only exists if the
				// bracket actually straddles 0.5.
				in_range = in_range && (T_p[0] >= 0.5f) && (T_p[MEDIAN_SPLIT] <= 0.5f);
			}

			// Pick the sub-interval that brackets 0.5 (== the last sample that
			// is still >= 0.5).  Written as a fully unrolled select so that
			// T_p never needs dynamic indexing and can stay in registers.
			int start_id = 0;
			T_lo = T_p[0];
			T_hi = T_p[1];
			#pragma unroll
			for (int p = 1; p < MEDIAN_SPLIT; p++)
			{
				const bool take = (T_p[p] >= 0.5f);
				T_lo = take ? T_p[p] : T_lo;
				T_hi = take ? T_p[p + 1] : T_hi;
				start_id = take ? p : start_id;
			}

			const float new_min = depth_min + (float)(start_id + 0) * interval;
			const float new_max = depth_min + (float)(start_id + 1) * interval;
			depth_min = new_min;
			depth_max = new_max;
		}

		const float denom = T_lo - T_hi;
		const float w_max = (denom > 0.0f) ? __saturatef((T_lo - 0.5f) / denom) : 0.0f;
		t_med = in_range ? (w_max * depth_max + (1.0f - w_max) * depth_min) : 0.0f;

		// --- analytic transmittance slope at t_med (for implicit diff) -----
		// d/dt log f_i = -0.5 * Gt/(1 - Gt) * |delta| * rsigma, and T(t_med)=0.5
		// => dT/dt = 0.5 * sum_i (d/dt log f_i) = sum_i -0.25 * ...
		{
			bool m_done = !in_range;
			int m_toDo = (int)max_contributor;
			uint32_t m_contrib = 0;
			for (int i = 0; i < m_rounds; i++, m_toDo -= BLOCK_SIZE)
			{
				block.sync();
				const int progress = i * BLOCK_SIZE + block.thread_rank();
				if (progress < (int)max_contributor)
				{
					const int coll_id = point_list[range.x + progress];
					collected_xy[block.thread_rank()] = points_xy_image[coll_id];
					collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
					collected_ray_planes[block.thread_rank()] = ray_planes[coll_id];
				}
				block.sync();

				for (int j = 0; !m_done && j < min(BLOCK_SIZE, m_toDo); j++)
				{
					m_contrib++;
					m_done = m_contrib >= last_contributor;

					const float2 xy = collected_xy[j];
					const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
					const float4 con_o = collected_conic_opacity[j];
					const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
					if (power > 0.0f)
						continue;
					const float alpha = min(0.99f, con_o.w * exp(power));
					if (alpha < 1.0f / 255.0f)
						continue;

					const float4 rp = collected_ray_planes[j];
					const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
					const float rsigma = rp.w;
					if (rsigma <= 0.0f)
						continue;	// hard step: contributes no slope

					const float t_delta = (t_med - t_peak) * rsigma;
					const float Gt = alpha * expf(-0.5f * t_delta * t_delta);	// <= 0.99
					dTdt += -0.25f * Gt / (1.0f - Gt) * fabsf(t_delta) * rsigma;
				}
			}
		}

		// t_med == 0 is reserved for "invalid" (it is indistinguishable from an
		// unwritten pixel), so reject the degenerate zero-width bracket too.
		median_ok = in_range && (t_med > 0.0f) && (-dTdt > MEDIAN_MIN_SLOPE);
		if (!median_ok)
		{
			t_med = 0.0f;
			dTdt = 0.0f;
		}
	}

	// All threads that treat valid pixel write out their final
	// rendering data to the frame and auxiliary buffers.
	if (inside)
	{
		final_T[pix_id] = T;
		n_contrib[pix_id] = last_contributor;
		float mean_depth = D / weight;

		for (int ch = 0; ch < CHANNELS; ch++)
			out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];

		// depth, normal, alpha, object
		out_color[DEPTH_OFFSET * H * W + pix_id] = mean_depth;
		out_color[ALPHA_OFFSET * H * W + pix_id] = weight;
		for (int ch = 0; ch < 3; ch++)
			out_color[(NORMAL_OFFSET + ch) * H * W + pix_id] = N[ch] / weight;
		if (obj_features != nullptr) {
			for (int ch = 0; ch < OBJECTS; ch++){
				out_color[(OBJECT_OFFSET + ch) * H * W + pix_id] = O[ch];}
		}
		if (NUM_DIST) {
			// add the background 
			const float distortion_before_normalized = distortion;
			// normalize
			distortion /= (1 - T) * (1 - T) + 1e-7;
			final_T[pix_id + H * W] = dist1;
			final_T[pix_id + 2 * H * W] = dist2;
			out_color[DISTORTION_OFFSET * H * W + pix_id] = distortion;
		}
		if (NUM_DEPTH2) {
			out_color[DEPTH2_OFFSET * H * W + pix_id] = dist1;
			out_color[(DEPTH2_OFFSET + 1) * H * W + pix_id] = dist2;
		}
		if (MEDIAN) {
			// camera-z depth, same convention as out_color[DEPTH_OFFSET]
			out_median_depth[pix_id] = median_ok ? (t_med * dir_z_cam) : 0.0f;
			out_median_valid[pix_id] = median_ok ? 1.0f : 0.0f;
			// cached for the backward pass (euclidean t and dT/dt at t_med)
			median_t_buf[pix_id] = t_med;
			median_dTdt_buf[pix_id] = dTdt;
		}
	}
}

template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA_count(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float4* __restrict__ conic_opacity,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	int* __restrict__ gaussian_count,
	float* __restrict__ important_score)
{
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W&& pix.y < H;
	// Done threads can help with fetching, but don't rasterize
	bool done = !inside;

	// Load start/end range of IDs to process in bit sorted list.
	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];

	// Initialize helper variables
	float T = 1.0f;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };

	// Iterate over batches until all done or range is complete
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// End if entire block votes that it is done rasterizing
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Collectively fetch per-Gaussian data from global to shared
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
		}
		block.sync();

		// Iterate over current batch
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current position in range
			contributor++;
			// Resample using conic matrix (cf. "Surface 
			// Splatting" by Zwicker et al., 2001)
			
			float2 xy = collected_xy[j];
			float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			float4 con_o = collected_conic_opacity[j];
			float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;
			
			

			// Eq. (2) from 3D Gaussian splatting paper.
			// Obtain alpha by multiplying with Gaussian opacity
			// and its exponential falloff from mean.
			// Avoid numerical instabilities (see paper appendix). 
			float alpha = min(0.99f, con_o.w * exp(power));
			if (alpha < 1.0f / 255.0f)
				continue;
			float test_T = T * (1 - alpha);
			if (test_T < 0.0001f)
			{
				done = true;
				continue;
			}
			gaussian_count[collected_id[j]]++;
			important_score[collected_id[j]] += con_o.w; //opacity

			//add count 
			
			//use alpha 

			// Eq. (3) from 3D Gaussian splatting paper.
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += features[collected_id[j] * CHANNELS + ch] * alpha * T;

			T = test_T;

			// Keep track of last range entry to update this
			// pixel.
			last_contributor = contributor;
		}
	}

	// All threads that treat valid pixel write out their final
	// rendering data to the frame and auxiliary buffers.
	if (inside)
	{
		final_T[pix_id] = T;
		n_contrib[pix_id] = last_contributor;
		for (int ch = 0; ch < CHANNELS; ch++)
			out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];
	}
}


template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA_visi(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ features,
	const float4* __restrict__ conic_opacity,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	int* __restrict__ gaussian_count,
	float* __restrict__ important_score)
{
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W&& pix.y < H;
	// Done threads can help with fetching, but don't rasterize
	bool done = !inside;

	// Load start/end range of IDs to process in bit sorted list.
	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];

	// Initialize helper variables
	float T = 1.0f;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };
	bool status = false;

	// Iterate over batches until all done or range is complete
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// End if entire block votes that it is done rasterizing
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Collectively fetch per-Gaussian data from global to shared
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
		}
		block.sync();

		// Iterate over current batch
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current position in range
			contributor++;
			// Resample using conic matrix (cf. "Surface 
			// Splatting" by Zwicker et al., 2001)
			
			float2 xy = collected_xy[j];
			float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			float4 con_o = collected_conic_opacity[j];
			float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;
			
			

			// Eq. (2) from 3D Gaussian splatting paper.
			// Obtain alpha by multiplying with Gaussian opacity
			// and its exponential falloff from mean.
			// Avoid numerical instabilities (see paper appendix). 
			float alpha = min(0.99f, con_o.w * exp(power));
			if (alpha < 1.0f / 255.0f)
				continue;
			float test_T = T * (1 - alpha);
			if (test_T < 0.0001f)
			{
				done = true;
				continue;
			}
			if (!status){
				gaussian_count[collected_id[j]]++;
				status = true;
			}

			//add count 
			
			//use alpha 

			// Eq. (3) from 3D Gaussian splatting paper.
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += features[collected_id[j] * CHANNELS + ch] * alpha * T;

			T = test_T;

			// Keep track of last range entry to update this
			// pixel.
			last_contributor = contributor;
		}
	}

	// All threads that treat valid pixel write out their final
	// rendering data to the frame and auxiliary buffers.
	if (inside)
	{
		final_T[pix_id] = T;
		n_contrib[pix_id] = last_contributor;
		for (int ch = 0; ch < CHANNELS; ch++)
			out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];
	}
}


template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA_visi_acc(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float4* __restrict__ conic_opacity,
	int* __restrict__ gaussian_count)
{
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	float2 pixf = { (float)pix.x, (float)pix.y };

	// Check if this thread is associated with a valid pixel or outside.
	bool inside = pix.x < W&& pix.y < H;
	// Done threads can help with fetching, but don't rasterize
	bool done = !inside;

	// Load start/end range of IDs to process in bit sorted list.
	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];

	// Initialize helper variables
	float T = 1.0f;
	bool status = false;

	// Iterate over batches until all done or range is complete
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		if (status){
			break;
		}
		// End if entire block votes that it is done rasterizing
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Collectively fetch per-Gaussian data from global to shared
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_xy[block.thread_rank()] = points_xy_image[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
		}
		block.sync();

		// Iterate over current batch
		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			// Keep track of current position in range
			// contributor++;
			// Resample using conic matrix (cf. "Surface 
			// Splatting" by Zwicker et al., 2001)
			
			float2 xy = collected_xy[j];
			float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			float4 con_o = collected_conic_opacity[j];
			float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;
			
			// Eq. (2) from 3D Gaussian splatting paper.
			// Obtain alpha by multiplying with Gaussian opacity
			// and its exponential falloff from mean.
			// Avoid numerical instabilities (see paper appendix). 
			float alpha = min(0.99f, con_o.w * exp(power));
			if (alpha < 1.0f / 255.0f)
				continue;
			float test_T = T * (1 - alpha);
			if (test_T < 0.0001f)
			{
				done = true;
				continue;
			}
			if (!status){
				gaussian_count[collected_id[j]]++;
				status = true;
				break;
			}
			//use alpha 

			// // Eq. (3) from 3D Gaussian splatting paper.
			// // Keep track of last range entry to update this
			// // pixel.
		}
	}

}


void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	const float2* means2D,
	const float3* means3D,
	const float* colors,
	const float* depths,
	const float* normals,
	const float* objects,
	const float* dirs,
	const float4* conic_opacity,
	const float4* ray_planes,
	const float focal_x, const float focal_y,
	float* final_T,
	uint32_t* n_contrib,
	uint32_t* max_contrib,
	const float* bg_color,
	float* out_color,
	float* out_median_depth,
	float* out_median_valid,
	float* median_t,
	float* median_dTdt,
	const bool* inside,
	const bool return_median_depth)
{
#define RENDER_CUDA_CALL(MEDIAN_FLAG)                                      \
	renderCUDA<NUM_CHANNELS, NUM_OBJECTS, MEDIAN_FLAG> << <grid, block >> > ( \
		ranges,                                                            \
		point_list,                                                        \
		W, H,                                                              \
		means2D,                                                           \
		means3D,                                                           \
		colors,                                                            \
		depths,                                                            \
		normals,                                                           \
		objects,                                                           \
		dirs,                                                              \
		conic_opacity,                                                     \
		ray_planes,                                                        \
		focal_x, focal_y,                                                  \
		final_T,                                                           \
		n_contrib,                                                         \
		max_contrib,                                                       \
		bg_color,                                                          \
		out_color,                                                         \
		out_median_depth,                                                  \
		out_median_valid,                                                  \
		median_t,                                                          \
		median_dTdt,                                                       \
		inside)

	if (return_median_depth)
		RENDER_CUDA_CALL(true);
	else
		RENDER_CUDA_CALL(false);

#undef RENDER_CUDA_CALL
}

void FORWARD::count_gaussian(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	const float2* means2D,
	const float* colors,
	const float4* conic_opacity,
	float* final_T,
	uint32_t* n_contrib,
	const float* bg_color,
	int* gaussians_count,
	float* important_score,
	float* out_color)
{
	renderCUDA_count<NUM_CHANNELS> << <grid, block >> > (
		ranges,
		point_list,
		W, H,
		means2D,
		colors,
		conic_opacity,
		final_T,
		n_contrib,
		bg_color,
		out_color,
		gaussians_count,
		important_score);
}


void FORWARD::visi_gaussian(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	const float2* means2D,
	const float* colors,
	const float4* conic_opacity,
	float* final_T,
	uint32_t* n_contrib,
	const float* bg_color,
	int* gaussians_count,
	float* important_score,
	float* out_color)
{
	renderCUDA_visi<NUM_CHANNELS> << <grid, block >> > (
		ranges,
		point_list,
		W, H,
		means2D,
		colors,
		conic_opacity,
		final_T,
		n_contrib,
		bg_color,
		out_color,
		gaussians_count,
		important_score);
}


void FORWARD::visi_gaussian_acc(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	const float2* means2D,
	const float4* conic_opacity,
	int* gaussians_count)
{
	renderCUDA_visi_acc<NUM_CHANNELS> << <grid, block >> > (
		ranges,
		point_list,
		W, H,
		means2D,
		conic_opacity,
		gaussians_count);
}


void FORWARD::preprocess(int P, int D, int M,
	const float* means3D,
	const glm::vec3* scales,
	const float scale_modifier,
	const glm::vec4* rotations,
	const float* opacities,
	const float* shs,
	bool* clamped,
	const float* cov3D_precomp,
	const float* colors_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const glm::vec3* cam_pos,
	const int W, int H,
	const float focal_x, float focal_y,
	const float tan_fovx, float tan_fovy,
	const float kernel_size,
	int* radii,
	float2* means2D,
	float3* means3D_view,
	float* depths,
	float* cov3Ds,
	float* rgb,
	float4* conic_opacity,
	float* coefs,
	float4* ray_planes,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	preprocessCUDA<NUM_CHANNELS> << <(P + 255) / 256, 256 >> > (
		P, D, M,
		means3D,
		scales,
		scale_modifier,
		rotations,
		opacities,
		shs,
		clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix,
		projmatrix,
		cam_pos,
		W, H,
		tan_fovx, tan_fovy,
		focal_x, focal_y,
		kernel_size,
		radii,
		means2D,
		means3D_view,
		depths,
		cov3Ds,
		rgb,
		conic_opacity,
		coefs,
		ray_planes,
		grid,
		tiles_touched,
		prefiltered
		);
}