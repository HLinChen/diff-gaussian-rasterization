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
#include "cov_utils.h"
#include "ray_plane.h"
#include <cstdlib>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

// Forward method for converting the input spherical harmonics
// coefficients of each Gaussian to a simple RGB color.
__device__ glm::vec3 computeColorFromSH(
	int idx, int deg, int max_coeffs,
	const glm::vec3* means, glm::vec3 campos,
	const float* shs, const float* sh_dc, const float* sh_rest, int M_rest,
	bool* clamped)
{
	// The implementation is loosely based on code for 
	// "Differentiable Point-Based Radiance Fields for 
	// Efficient View Synthesis" by Zhang et al. (2022)
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	const bool split = (sh_dc != nullptr);
	const glm::vec3* sh_all = split ? nullptr : (((const glm::vec3*)shs) + idx * max_coeffs);
	const glm::vec3 sh0 = split ? ((const glm::vec3*)sh_dc)[idx] : sh_all[0];
	const glm::vec3* sh_r = split ? (((const glm::vec3*)sh_rest) + idx * M_rest) : (sh_all + 1);
	glm::vec3 result = SH_C0 * sh0;

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result - SH_C1 * y * sh_r[0] + SH_C1 * z * sh_r[1] - SH_C1 * x * sh_r[2];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * sh_r[3] +
				SH_C2[1] * yz * sh_r[4] +
				SH_C2[2] * (2.0f * zz - xx - yy) * sh_r[5] +
				SH_C2[3] * xz * sh_r[6] +
				SH_C2[4] * (xx - yy) * sh_r[7];

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * sh_r[8] +
					SH_C3[1] * xy * z * sh_r[9] +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * sh_r[10] +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh_r[11] +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * sh_r[12] +
					SH_C3[5] * z * (xx - yy) * sh_r[13] +
					SH_C3[6] * x * (xx - 3.0f * yy) * sh_r[14];
			}
		}
	}
	result += 0.5f;

	// RGB colors are clamped to positive values. If values are
	// clamped, we need to keep track of this for the backward pass.
	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::vec3(fmaxf(result.x, 0.0f), fmaxf(result.y, 0.0f), fmaxf(result.z, 0.0f));
}

// computeCov2D / computeCov3D used to be defined here.  They now live (verbatim)
// in cov_utils.h as __forceinline__ __device__ so the forward-only
// transmittance query in transmittance.cu can reuse exactly the same 2D conic.
// Keeping local copies here as well would be an ODR / redefinition error.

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
	float3* ray_plane_normals,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered,
	const float* sh_dc,
	const float* sh_rest,
	int M_rest,
	bool geo_only)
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
	// Exact lossless analytical bounding radius matching the alpha < 1/255 cutoff
	// in renderCUDA & BACKWARD::renderCUDA: any pixel outside sigma_mult * sqrt(lambda_max)
	// has con_o.w * exp(power) < 1/255 and is guaranteed to be skipped.
	const float op_eff = opacities[idx] * coef;
	if (op_eff < 1.0f / 255.0f)
		return;
	const float sigma_mult = fminf(3.0f, sqrtf(fmaxf(0.0f, 2.0f * logf(255.0f * op_eff))));
	float mid = 0.5f * (cov.x + cov.z);
	float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
	float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
	float my_radius = ceil(sigma_mult * sqrt(max(lambda1, lambda2)));
	if (my_radius <= 0.0f)
		return;
	float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };
	const float4 con_o_val = { conic.x, conic.y, conic.z, op_eff };
	uint2 rect_min, rect_max;
	float tau_safe;
	computeAnisoTileRect(point_image, con_o_val, (int)my_radius, grid, rect_min, rect_max, tau_safe);
	if ((rect_max.x - rect_min.x) * (rect_max.y - rect_min.y) == 0)
		return;

	uint32_t touched = 0;
	for (uint32_t ty = rect_min.y; ty < rect_max.y; ty++)
	{
		for (uint32_t tx = rect_min.x; tx < rect_max.x; tx++)
		{
			if (tileHitsGaussian(point_image, con_o_val, (int)tx, (int)ty, W, H, tau_safe))
				touched++;
		}
	}
	if (touched == 0)
		return;

	// If colors have been precomputed, use them, otherwise convert
	// spherical harmonics coefficients to RGB color (skipped in geo_only mode).
	if (!geo_only && colors_precomp == nullptr)
	{
		glm::vec3 result = computeColorFromSH(idx, D, M, (glm::vec3*)orig_points, *cam_pos, shs, sh_dc, sh_rest, M_rest, clamped);
		rgb[idx * C + 0] = result.x;
		rgb[idx * C + 1] = result.y;
		rgb[idx * C + 2] = result.z;
	}

	// GGGS stochastic-solid ray parameterisation (needed for the optional
	// continuous median depth and/or the optional analytic ray-plane normal;
	// both pointers null keeps this free).
	if (ray_planes != nullptr || ray_plane_normals != nullptr)
	{
		float4 ray_plane = { 0.f, 0.f, 0.f, 0.f };
		float3 ray_normal = { 0.f, 0.f, 0.f };
		computeRayPlane(
			p_orig, focal_x, focal_y, tan_fovx, tan_fovy,
			cov3D, viewmatrix,
			(scales != nullptr && rotations != nullptr) ? (const glm::vec3*)(scales + idx) : nullptr,
			(scales != nullptr && rotations != nullptr) ? (const glm::vec4*)(rotations + idx) : nullptr,
			scale_modifier,
			ray_plane,
			(ray_plane_normals != nullptr) ? &ray_normal : nullptr);
		if (ray_planes != nullptr)
			ray_planes[idx] = ray_plane;
		if (ray_plane_normals != nullptr)
			ray_plane_normals[idx] = ray_normal;
	}

	// Store some useful helper data for the next steps.
	depths[idx] = p_view.z;
	pints_xyz_view[idx] = p_view;
	radii[idx] = my_radius;
	points_xy_image[idx] = point_image;
	// Inverse 2D covariance and opacity neatly pack into one float4.
	// coef == 1.0f exactly when kernel_size == 0, so this is bitwise identical
	// to the legacy `opacities[idx]`.
	conic_opacity[idx] = con_o_val;
	coefs[idx] = coef;
	tiles_touched[idx] = touched;
}

// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching 
// and rasterizing data.
template <uint32_t CHANNELS, uint32_t OBJECTS, bool MEDIAN, bool ANALYTIC_NORMAL, bool GEO_ONLY>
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
	const float3* __restrict__ ray_plane_normals,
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
	const bool* __restrict__ inside_gs,
	const uint32_t* __restrict__ sorted_tile_ids)
{
	// grid block thread; 一个block对应一个tile，一个thread对应一个pixel
	// cuda 并行: 一个block处理一个tile，整个屏幕/图片被划分成多个tile。每个block是16x16的
	// Identify current tile and associated min/max pixel range.
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;											// 水平有多少个block
	uint32_t block_id = (sorted_tile_ids != nullptr)
		? sorted_tile_ids[block.group_index().x]
		: (block.group_index().y * horizontal_blocks + block.group_index().x);
	uint32_t tile_x = block_id % horizontal_blocks;
	uint32_t tile_y = block_id / horizontal_blocks;
	uint2 pix_min = { tile_x * BLOCK_X, tile_y * BLOCK_Y };												// 这个block/tile 起始的pixel位置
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

	// Load start/end range of IDs to process in bit sorted list.
	// 当前处理的tile对应的3D gaussian的起始id和结束id
	uint2 range = ranges[block_id];																		// 当前处理的tile对应的3D gaussian的起始id和结束id
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);								// 处理多少轮，每轮处理一个block_size的3D gaussian;
	int toDo = range.y - range.x;																		// 当前处理的tile对应的3D gaussian的个数

	// Allocate storage for batches of collectively fetched data.
	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float collected_n_dot_x[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
	__shared__ bool collected_inside[BLOCK_SIZE];
	__shared__ float4 collected_ray_planes[MEDIAN ? BLOCK_SIZE : 1];
	__shared__ float3 collected_anormals[ANALYTIC_NORMAL ? BLOCK_SIZE : 1];
	__shared__ float collected_colors[(!GEO_ONLY) ? (CHANNELS * BLOCK_SIZE) : 1];
	__shared__ float collected_objects[(!GEO_ONLY) ? (OBJECTS * BLOCK_SIZE) : 1];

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
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
			collected_inside[block.thread_rank()] = inside_gs[coll_id];
			if (MEDIAN)
				collected_ray_planes[block.thread_rank()] = ray_planes[coll_id];
			float3 n_geo_tid = { 0.0f, 0.0f, 0.0f };
			if (ANALYTIC_NORMAL)
			{
				const float3 an = ray_plane_normals[coll_id];
				collected_anormals[block.thread_rank()] = an;
				n_geo_tid = (normals != nullptr)
					? float3{ normals[coll_id * 3], normals[coll_id * 3 + 1], normals[coll_id * 3 + 2] }
					: an;
			}
			else if (normals != nullptr)
			{
				n_geo_tid = { normals[coll_id * 3], normals[coll_id * 3 + 1], normals[coll_id * 3 + 2] };
			}
			collected_n_dot_x[block.thread_rank()] = (dirs != nullptr) ? dot(n_geo_tid, points_xyz_view[coll_id]) : 0.0f;
			if (!GEO_ONLY)
			{
				for (int ch = 0; ch < CHANNELS; ch++)
					collected_colors[ch * BLOCK_SIZE + block.thread_rank()] = features[coll_id * CHANNELS + ch];
				if (obj_features != nullptr)
				{
					for (int ch = 0; ch < OBJECTS; ch++)
						collected_objects[ch * BLOCK_SIZE + block.thread_rank()] = obj_features[coll_id * OBJECTS + ch];
				}
			}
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
			// Conservative pre-exp cull: con_o.w <= 1.0f => power < -5.542f guarantees alpha < 1/255 (bit-exact).
			if (power > 0.0f || power < -5.542f)
				continue;

			// Eq. (2) from 3D Gaussian splatting paper.
			// Hoisted above normal gather & intersect() (pure continue guard, bitwise identical).
			float alpha = min(0.99f, con_o.w * exp(power));
			if (alpha < 1.0f / 255.0f)
				continue;

			// `normal_geo` parameterises the ray-plane DEPTH (auxiliary.h::intersect),
			// `normal_out` is what gets alpha-blended into outmap[NORMAL_OFFSET..].
			// They differ only when the analytic ray-plane normal is enabled:
			// the depth stays on the Python-side normals (bitwise unchanged)
			// unless no normals were supplied at all.
			const int gid_j = collected_id[j];
			float3 normal_geo;
			float3 normal_out;
			if (ANALYTIC_NORMAL)
			{
				normal_out = collected_anormals[j];
				normal_geo = (normals != nullptr)
					? float3{ normals[gid_j * 3], normals[gid_j * 3 + 1], normals[gid_j * 3 + 2] }
					: normal_out;
			}
			else
			{
				normal_geo = { normals[gid_j * 3], normals[gid_j * 3 + 1], normals[gid_j * 3 + 2] };
				normal_out = normal_geo;
			}
			float depth;
			if (dirs != nullptr) {
				depth = (collected_n_dot_x[j] / dot(normal_geo, dir_pix)) * dir_pix.z;
			}
			else {
				depth = depths[gid_j];
			}
			if (depth < NEAR_PLANE)
				continue;

			bool inside_g = collected_inside[j];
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
			if (!GEO_ONLY)
			{
				for (int ch = 0; ch < CHANNELS; ch++)
					C[ch] += collected_colors[ch * BLOCK_SIZE + j] * w;

				if (obj_features != nullptr) {
					for (int ch = 0; ch < OBJECTS; ch++){
						O[ch] += collected_objects[ch * BLOCK_SIZE + j] * w;}
				}
			}
			weight += w;

			if (inside_g){
				D += depth * w;
				if (!GEO_ONLY)
				{
					if (NUM_DEPTH2) {
						const float depth_ndc = (FAR_PLANE * depth - FAR_PLANE * NEAR_PLANE) / ((FAR_PLANE - NEAR_PLANE) * depth);
						dist1 += depth_ndc * w;
						dist2 += depth_ndc * depth_ndc * w;
					}

					for (int ch = 0; ch < 3; ch++)
						N[ch] += index(normal_out, ch) * w;
				}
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
	// Always export block-wide max(last_contributor) so medianDepthCUDA and
	// BACKWARD::renderCUDA can bound their walks at `range.x + max_contrib[block_id]`
	// instead of `range.y`, skipping all occluded back-of-tile Gaussians bit-identically.
	__shared__ uint32_t s_block_max;
	if (block.thread_rank() == 0)
		s_block_max = 0;
	block.sync();
	const uint32_t warp_max_lc = __reduce_max_sync(0xffffffffu, last_contributor);
	if ((block.thread_rank() & 31) == 0)
		atomicMax(&s_block_max, warp_max_lc);
	block.sync();
	if (block.thread_rank() == 0)
		max_contrib[block_id] = s_block_max;

	// All threads that treat valid pixel write out their final
	// rendering data to the frame and auxiliary buffers.
	if (inside)
	{
		final_T[pix_id] = T;
		n_contrib[pix_id] = last_contributor;
		float mean_depth = D / weight;

		if (!GEO_ONLY)
		{
			for (int ch = 0; ch < CHANNELS; ch++)
				out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];
		}

		// depth, normal, alpha, object
		out_color[DEPTH_OFFSET * H * W + pix_id] = mean_depth;
		out_color[ALPHA_OFFSET * H * W + pix_id] = weight;
		if (!GEO_ONLY)
		{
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
		}
		if (MEDIAN) {
			// Pass discrete median initialisation to medianDepthCUDA via
			// median_t_buf (zero extra VRAM; overwritten with final t_med).
			median_t_buf[pix_id] = mDepthinit;
		}
	}
}

// Dedicated GGGS continuous median-depth solver kernel (0 local stack, 10.2 KB SMEM).
// Uses 3 sweeps x 16 sub-intervals (16^3 = 4096 bins, final width 1.95e-4 -> O(dt^2)~1e-8
// linear-interp accuracy) + exact final-bracket secant slope dT/dt = (T_hi - T_lo) / (depth_max - depth_min),
// cutting 6 global tile walks down to 3 with zero overflow fallback and full occupancy.
static int getFastExpFlagFwd()
{
	static int flag = -1;
	if (flag < 0)
	{
		const char* e = std::getenv("VCR_FAST_EXP");
		flag = (e && e[0] == '1') ? 1 : 0;
	}
	return flag;
}

static int getMedianCompactFlag()
{
	static int flag = -1;
	if (flag < 0)
	{
		const char* e = std::getenv("VCR_MEDIAN_COMPACT");
		flag = (e && e[0] == '1') ? 1 : 0;
	}
	return flag;
}

static int getMedianSolverMode()
{
	static int mode = -1;
	if (mode < 0)
	{
		const char* e = std::getenv("VCR_MEDIAN_SOLVER");
		mode = (e && e[0] >= '0' && e[0] <= '4') ? (e[0] - '0') : 3;
	}
	return mode;
}

static int getMedianSplitIters()
{
	static int iters = -1;
	if (iters < 0)
	{
		const char* e = std::getenv("VCR_MEDIAN_ITERS");
		iters = (e && e[0] >= '1' && e[0] <= '9') ? std::atoi(e) : MEDIAN_SPLIT_ITERATIONS;
		if (iters < 1) iters = 1;
		if (iters > MEDIAN_SPLIT_ITERATIONS) iters = MEDIAN_SPLIT_ITERATIONS;
	}
	return iters;
}

template <bool FAST_EXP>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
medianDepthCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ dirs,
	const float4* __restrict__ conic_opacity,
	const float4* __restrict__ ray_planes,
	const float focal_x, const float focal_y,
	const float* __restrict__ final_T,
	const uint32_t* __restrict__ n_contrib,
	const uint32_t* __restrict__ max_contrib,
	float* __restrict__ out_median_depth,
	float* __restrict__ out_median_valid,
	float* __restrict__ median_t_buf,
	float* __restrict__ median_dTdt_buf,
	const uint32_t* __restrict__ sorted_tile_ids,
	const int median_split_iters)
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

	float dir_z_cam = 1.0f;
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

	const uint2 range = ranges[block_id];
	const float T = inside ? final_T[pix_id] : 1.0f;
	const uint32_t last_contributor = inside ? n_contrib[pix_id] : 0;
	const float mDepthinit = inside ? median_t_buf[pix_id] : 0.0f;

	float depth_min = fmaxf(mDepthinit - MEDIAN_SAMPLE_RANGE, 0.f);
	float depth_max = fmaxf(mDepthinit + MEDIAN_SAMPLE_RANGE, 0.f);
	bool in_range = inside && (T <= MEDIAN_MIN_TRANSMITTANCE) && (last_contributor > 0);

	// Tighten max_contributor over `in_range` pixels only so non-saturating sky pixels
	// (which carry last_contributor == tile_len) do not inflate m_rounds (bit-exact).
	__shared__ uint32_t s_max_last;
	if (block.thread_rank() == 0)
		s_max_last = 0;
	block.sync();
	const uint32_t w_max_last = __reduce_max_sync(0xffffffffu, in_range ? last_contributor : 0u);
	if ((block.thread_rank() & 31) == 0)
		atomicMax(&s_max_last, w_max_last);
	block.sync();
	const uint32_t max_contributor = min((uint32_t)(range.y - range.x), min(max_contrib[block_id], s_max_last));
	const int m_rounds = ((int)max_contributor + BLOCK_SIZE - 1) / BLOCK_SIZE;

	float t_med = 0.0f;
	float dTdt = 0.0f;
	bool median_ok = false;

	if (max_contributor > 0 && __syncthreads_count(!in_range) < BLOCK_SIZE)
	{
		constexpr float MEDIAN_SLOPE_CUTOFF = 8.0f;
		constexpr int BITMAP_MAX_GAUSSIANS = 16384;
		constexpr int BITMAP_WORDS_PER_WARP = BITMAP_MAX_GAUSSIANS / 32; // 512 words = 2 KiB/warp
		const int tid = (int)block.thread_rank();
		const int warp_id = tid >> 5;
		const int lane_id = tid & 31;

		__shared__ float2 collected_xy[BLOCK_SIZE];
		__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
		__shared__ float4 collected_ray_planes[BLOCK_SIZE];
		__shared__ uint32_t s_warp_bitmap[BLOCK_SIZE / 32][BITMAP_WORDS_PER_WARP];

		float T_lo = 1.0f;
		float T_hi = 1.0f;
		float T_p[MEDIAN_SPLIT + 1];

		for (int it = 0; it < median_split_iters; it++)
		{
			const float interval = (depth_max - depth_min) * (1.0f / (float)MEDIAN_SPLIT);
			const float ts_hi = depth_min + interval * (float)MEDIAN_SPLIT;
			const bool reuse_lo = (it > 0);
			const bool reuse_hi = (it > 0) && (ts_hi == depth_max);
			const int s_lo = reuse_lo ? 1 : 0;
			const int s_hi = reuse_hi ? (MEDIAN_SPLIT - 1) : MEDIAN_SPLIT;

			#pragma unroll
			for (int s = 0; s <= MEDIAN_SPLIT; s++)
				T_p[s] = 1.0f;
			if (reuse_lo)
				T_p[0] = T_lo;
			if (reuse_hi)
				T_p[MEDIAN_SPLIT] = T_hi;

			int m_toDo = (int)max_contributor;
			for (int i = 0; i < m_rounds; i++, m_toDo -= BLOCK_SIZE)
			{
				const uint32_t g_base = (uint32_t)(i * BLOCK_SIZE);
				if (m_rounds > 1)
				{
					const bool done_round = (!in_range) || (g_base >= last_contributor);
					if (__syncthreads_count(done_round) == BLOCK_SIZE)
						break;
				}
				if (it == 0 || m_rounds > 1)
				{
					const int progress = (int)g_base + tid;
					if (progress < (int)max_contributor)
					{
						const int coll_id = point_list[range.x + progress];
						collected_xy[tid] = points_xy_image[coll_id];
						collected_conic_opacity[tid] = conic_opacity[coll_id];
						collected_ray_planes[tid] = ray_planes[coll_id];
					}
					block.sync();
				}

				const int limit = min(BLOCK_SIZE, m_toDo);
				const bool use_bmp_round = (g_base < (uint32_t)BITMAP_MAX_GAUSSIANS);

				if (it == 0 && use_bmp_round)
				{
					// Pass 0: warp-uniform scan over 8x32 chunks; record 1-bit warp union of
					// 2D-hitting, non-occluded, non-behind-8sigma Gaussians (bit-exact for passes 1..5 & Walk 6).
					const int n_words = (limit + 31) >> 5;
					for (int w = 0; w < n_words; w++)
					{
						const int j_base = w << 5;
						const int j_end = min(32, limit - j_base);
						uint32_t word_mask = 0u;
						for (int b = 0; b < j_end; b++)
						{
							const int j = j_base + b;
							const uint32_t g_idx = g_base + (uint32_t)j;
							bool hit_bmp = false;
							if (in_range && g_idx < last_contributor)
							{
								const float2 xy = collected_xy[j];
								const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
								const float4 con_o = collected_conic_opacity[j];
								const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
								if (!(power > 0.0f || power < -5.542f))
								{
									const float4 rp = collected_ray_planes[j];
									const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
									const float rsigma = rp.w;
									const bool behind_8s = (rsigma <= 0.0f)
										? (ts_hi <= t_peak)
										: ((ts_hi - t_peak) * rsigma <= -MEDIAN_SLOPE_CUTOFF);
									if (!behind_8s)
									{
										hit_bmp = true;
										const bool behind_6s = (rsigma > 0.0f)
											&& ((ts_hi - t_peak) * rsigma <= -MEDIAN_GAUSS_CUTOFF);
										if (!behind_6s)
										{
											const float exp_p = FAST_EXP ? __expf(power) : exp(power);
											const float alpha = min(0.99f, con_o.w * exp_p);
											if (alpha >= 1.0f / 255.0f)
											{
												const float oma = 1.0f - alpha;
												if (rsigma <= 0.0f)
												{
													if (depth_min > t_peak)
													{
														#pragma unroll
														for (int s = 0; s <= MEDIAN_SPLIT; s++)
															T_p[s] *= oma;
													}
													else
													{
														#pragma unroll
														for (int s = 0; s <= MEDIAN_SPLIT; s++)
														{
															const float ts = depth_min + interval * s;
															if (ts > t_peak)
																T_p[s] *= oma;
														}
													}
												}
												else
												{
													const float d_lo = (depth_min - t_peak) * rsigma;
													if (d_lo >= MEDIAN_GAUSS_CUTOFF)
													{
														#pragma unroll
														for (int s = 0; s <= MEDIAN_SPLIT; s++)
															T_p[s] *= oma;
													}
													else
													{
														#pragma unroll
														for (int s = 0; s <= MEDIAN_SPLIT; s++)
														{
															const float ts = depth_min + interval * s;
															const float delta = (ts - t_peak) * rsigma;
															if (delta <= -MEDIAN_GAUSS_CUTOFF)
																continue;
															if (delta >= MEDIAN_GAUSS_CUTOFF)
															{
																T_p[s] *= oma;
																continue;
															}
															const float g = FAST_EXP ? __expf(-0.5f * delta * delta) : expf(-0.5f * delta * delta);
															const float one_minus_gaussian = 1.0f - alpha * g;
															T_p[s] *= (ts > t_peak ? oma : one_minus_gaussian) * rsqrtf(one_minus_gaussian);
														}
													}
												}
											}
										}
									}
								}
							}
							if (__any_sync(0xffffffffu, hit_bmp))
								word_mask |= (1u << b);
						}
						if (lane_id == 0)
							s_warp_bitmap[warp_id][i * 8 + w] = word_mask;
					}
					if (lane_id == 0)
					{
						for (int w = n_words; w < 8; w++)
							s_warp_bitmap[warp_id][i * 8 + w] = 0u;
					}
				}
				else if (it > 0 && use_bmp_round)
				{
					// Passes 1..4: jump strictly over set bits in ascending order via __ffs (bit-exact).
					if (in_range && g_base < last_contributor)
					{
						const int n_words = (limit + 31) >> 5;
						for (int w = 0; w < n_words; w++)
						{
							uint32_t mask = s_warp_bitmap[warp_id][i * 8 + w];
							while (mask)
							{
								const int b = __ffs(mask) - 1;
								mask &= mask - 1;
								const int j = (w << 5) | b;
								if (g_base + (uint32_t)j >= last_contributor)
									break;

								const float2 xy = collected_xy[j];
								const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
								const float4 con_o = collected_conic_opacity[j];
								const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
								if (power > 0.0f || power < -5.542f)
									continue;

								const float4 rp = collected_ray_planes[j];
								const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
								const float rsigma = rp.w;
								if (rsigma <= 0.0f)
								{
									if (ts_hi <= t_peak)
										continue;
								}
								else
								{
									if ((ts_hi - t_peak) * rsigma <= -MEDIAN_GAUSS_CUTOFF)
										continue;
								}

								const float exp_p = FAST_EXP ? __expf(power) : exp(power);
								const float alpha = min(0.99f, con_o.w * exp_p);
								if (alpha < 1.0f / 255.0f)
									continue;

								const float oma = 1.0f - alpha;
								if (rsigma <= 0.0f)
								{
									if (depth_min > t_peak)
									{
										#pragma unroll
										for (int s = 0; s <= MEDIAN_SPLIT; s++)
											if (s >= s_lo && s <= s_hi) T_p[s] *= oma;
									}
									else
									{
										#pragma unroll
										for (int s = 0; s <= MEDIAN_SPLIT; s++)
										{
											if (s >= s_lo && s <= s_hi)
											{
												const float ts = depth_min + interval * s;
												if (ts > t_peak) T_p[s] *= oma;
											}
										}
									}
								}
								else
								{
									const float d_lo = (depth_min - t_peak) * rsigma;
									if (d_lo >= MEDIAN_GAUSS_CUTOFF)
									{
										#pragma unroll
										for (int s = 0; s <= MEDIAN_SPLIT; s++)
											if (s >= s_lo && s <= s_hi) T_p[s] *= oma;
									}
									else
									{
										#pragma unroll
										for (int s = 0; s <= MEDIAN_SPLIT; s++)
										{
											if (s < s_lo || s > s_hi) continue;
											const float ts = depth_min + interval * s;
											const float delta = (ts - t_peak) * rsigma;
											if (delta <= -MEDIAN_GAUSS_CUTOFF) continue;
											if (delta >= MEDIAN_GAUSS_CUTOFF) { T_p[s] *= oma; continue; }
											const float g = FAST_EXP ? __expf(-0.5f * delta * delta) : expf(-0.5f * delta * delta);
											const float one_minus_gaussian = 1.0f - alpha * g;
											T_p[s] *= (ts > t_peak ? oma : one_minus_gaussian) * rsqrtf(one_minus_gaussian);
										}
									}
								}
							}
						}
					}
				}
				else
				{
					// Uncompressed tail (> 16,384 Gaussians/tile) fallback.
					for (int j = 0; in_range && j < limit; j++)
					{
						if (g_base + (uint32_t)j >= last_contributor)
							break;

						const float2 xy = collected_xy[j];
						const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
						const float4 con_o = collected_conic_opacity[j];
						const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
						if (power > 0.0f || power < -5.542f)
							continue;

						const float4 rp = collected_ray_planes[j];
						const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
						const float rsigma = rp.w;
						if (rsigma <= 0.0f)
						{
							if (ts_hi <= t_peak) continue;
						}
						else
						{
							if ((ts_hi - t_peak) * rsigma <= -MEDIAN_GAUSS_CUTOFF) continue;
						}

						const float exp_p = FAST_EXP ? __expf(power) : exp(power);
						const float alpha = min(0.99f, con_o.w * exp_p);
						if (alpha < 1.0f / 255.0f)
							continue;

						const float oma = 1.0f - alpha;
						if (rsigma <= 0.0f)
						{
							if (depth_min > t_peak)
							{
								#pragma unroll
								for (int s = 0; s <= MEDIAN_SPLIT; s++)
									if (s >= s_lo && s <= s_hi) T_p[s] *= oma;
							}
							else
							{
								#pragma unroll
								for (int s = 0; s <= MEDIAN_SPLIT; s++)
								{
									if (s >= s_lo && s <= s_hi)
									{
										const float ts = depth_min + interval * s;
										if (ts > t_peak) T_p[s] *= oma;
									}
								}
							}
						}
						else
						{
							const float d_lo = (depth_min - t_peak) * rsigma;
							if (d_lo >= MEDIAN_GAUSS_CUTOFF)
							{
								#pragma unroll
								for (int s = 0; s <= MEDIAN_SPLIT; s++)
									if (s >= s_lo && s <= s_hi) T_p[s] *= oma;
							}
							else
							{
								#pragma unroll
								for (int s = 0; s <= MEDIAN_SPLIT; s++)
								{
									if (s < s_lo || s > s_hi) continue;
									const float ts = depth_min + interval * s;
									const float delta = (ts - t_peak) * rsigma;
									if (delta <= -MEDIAN_GAUSS_CUTOFF) continue;
									if (delta >= MEDIAN_GAUSS_CUTOFF) { T_p[s] *= oma; continue; }
									const float g = FAST_EXP ? __expf(-0.5f * delta * delta) : expf(-0.5f * delta * delta);
									const float one_minus_gaussian = 1.0f - alpha * g;
									T_p[s] *= (ts > t_peak ? oma : one_minus_gaussian) * rsqrtf(one_minus_gaussian);
								}
							}
						}
					}
				}
			}

			if (it == 0)
			{
				__syncwarp();
				in_range = in_range && (T_p[0] >= 0.5f) && (T_p[MEDIAN_SPLIT] <= 0.5f);
			}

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

		// Analytic transmittance slope at t_med (bitmap-accelerated, bit-exact)
		{
			int m_toDo = (int)max_contributor;
			for (int i = 0; i < m_rounds; i++, m_toDo -= BLOCK_SIZE)
			{
				const uint32_t g_base = (uint32_t)(i * BLOCK_SIZE);
				if (m_rounds > 1)
				{
					const bool done_round = (!in_range) || (g_base >= last_contributor);
					if (__syncthreads_count(done_round) == BLOCK_SIZE)
						break;
					const int progress = (int)g_base + tid;
					if (progress < (int)max_contributor)
					{
						const int coll_id = point_list[range.x + progress];
						collected_xy[tid] = points_xy_image[coll_id];
						collected_conic_opacity[tid] = conic_opacity[coll_id];
						collected_ray_planes[tid] = ray_planes[coll_id];
					}
					block.sync();
				}

				const int limit = min(BLOCK_SIZE, m_toDo);
				if (g_base < (uint32_t)BITMAP_MAX_GAUSSIANS)
				{
					if (in_range && g_base < last_contributor)
					{
						const int n_words = (limit + 31) >> 5;
						for (int w = 0; w < n_words; w++)
						{
							uint32_t mask = s_warp_bitmap[warp_id][i * 8 + w];
							while (mask)
							{
								const int b = __ffs(mask) - 1;
								mask &= mask - 1;
								const int j = (w << 5) | b;
								if (g_base + (uint32_t)j >= last_contributor)
									break;

								const float2 xy = collected_xy[j];
								const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
								const float4 con_o = collected_conic_opacity[j];
								const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
								if (power > 0.0f || power < -5.542f)
									continue;

								const float4 rp = collected_ray_planes[j];
								const float rsigma = rp.w;
								if (rsigma <= 0.0f)
									continue;
								const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
								const float t_delta = (t_med - t_peak) * rsigma;
								const float abs_delta = fabsf(t_delta);
								if (abs_delta >= MEDIAN_SLOPE_CUTOFF)
									continue;

								const float exp_p = FAST_EXP ? __expf(power) : exp(power);
								const float alpha = min(0.99f, con_o.w * exp_p);
								if (alpha < 1.0f / 255.0f)
									continue;

								const float Gt = alpha * (FAST_EXP ? __expf(-0.5f * t_delta * t_delta) : expf(-0.5f * t_delta * t_delta));
								dTdt += -0.25f * Gt / (1.0f - Gt) * abs_delta * rsigma;
							}
						}
					}
				}
				else
				{
					for (int j = 0; in_range && j < limit; j++)
					{
						if (g_base + (uint32_t)j >= last_contributor)
							break;

						const float2 xy = collected_xy[j];
						const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
						const float4 con_o = collected_conic_opacity[j];
						const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
						if (power > 0.0f || power < -5.542f)
							continue;

						const float4 rp = collected_ray_planes[j];
						const float rsigma = rp.w;
						if (rsigma <= 0.0f)
							continue;
						const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
						const float t_delta = (t_med - t_peak) * rsigma;
						const float abs_delta = fabsf(t_delta);
						if (abs_delta >= MEDIAN_SLOPE_CUTOFF)
							continue;

						const float exp_p = FAST_EXP ? __expf(power) : exp(power);
						const float alpha = min(0.99f, con_o.w * exp_p);
						if (alpha < 1.0f / 255.0f)
							continue;

						const float Gt = alpha * (FAST_EXP ? __expf(-0.5f * t_delta * t_delta) : expf(-0.5f * t_delta * t_delta));
						dTdt += -0.25f * Gt / (1.0f - Gt) * abs_delta * rsigma;
					}
				}
			}
		}

		median_ok = in_range && (t_med > 0.0f) && (-dTdt > MEDIAN_MIN_SLOPE);
		if (!median_ok)
		{
			t_med = 0.0f;
			dTdt = 0.0f;
		}
	}

	if (inside)
	{
		out_median_depth[pix_id] = median_ok ? (t_med * dir_z_cam) : 0.0f;
		out_median_valid[pix_id] = median_ok ? 1.0f : 0.0f;
		median_t_buf[pix_id] = t_med;
		median_dTdt_buf[pix_id] = dTdt;
	}
}


// ---------------------------------------------------------------------------
// Direction 2 (gated: VCR_MEDIAN_COMPACT=1): Block-level progressive active-list
// compaction (s_active_pos) + per-pixel permanent foreground accumulation (T_front_perm).
// ---------------------------------------------------------------------------
template <bool FAST_EXP>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
medianDepthCompactCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ dirs,
	const float4* __restrict__ conic_opacity,
	const float4* __restrict__ ray_planes,
	const float focal_x, const float focal_y,
	const float* __restrict__ final_T,
	const uint32_t* __restrict__ n_contrib,
	const uint32_t* __restrict__ max_contrib,
	float* __restrict__ out_median_depth,
	float* __restrict__ out_median_valid,
	float* __restrict__ median_t_buf,
	float* __restrict__ median_dTdt_buf,
	const uint32_t* __restrict__ sorted_tile_ids,
	const int median_split_iters)
{
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint32_t block_id = (sorted_tile_ids != nullptr)
		? sorted_tile_ids[block.group_index().x]
		: (block.group_index().y * horizontal_blocks + block.group_index().x);
	const uint32_t tile_x = block_id % horizontal_blocks;
	const uint32_t tile_y = block_id / horizontal_blocks;
	const uint2 pix = { tile_x * BLOCK_X + block.thread_index().x, tile_y * BLOCK_Y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x, (float)pix.y };
	const bool inside = pix.x < W && pix.y < H;

	float dir_z_cam = 1.0f;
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

	const uint2 range = ranges[block_id];
	const float T = inside ? final_T[pix_id] : 1.0f;
	const uint32_t last_contributor = inside ? n_contrib[pix_id] : 0;
	const float mDepthinit = inside ? median_t_buf[pix_id] : 0.0f;

	float depth_min = fmaxf(mDepthinit - MEDIAN_SAMPLE_RANGE, 0.f);
	float depth_max = fmaxf(mDepthinit + MEDIAN_SAMPLE_RANGE, 0.f);
	bool in_range = inside && (T <= MEDIAN_MIN_TRANSMITTANCE) && (last_contributor > 0);

	__shared__ uint32_t s_max_last;
	if (block.thread_rank() == 0) s_max_last = 0;
	block.sync();
	const uint32_t w_max_last = __reduce_max_sync(0xffffffffu, in_range ? last_contributor : 0u);
	if ((block.thread_rank() & 31) == 0) atomicMax(&s_max_last, w_max_last);
	block.sync();
	const uint32_t max_contributor = min((uint32_t)(range.y - range.x), min(max_contrib[block_id], s_max_last));

	float t_med = 0.0f;
	float dTdt = 0.0f;
	bool median_ok = false;

	if (max_contributor > 0 && __syncthreads_count(!in_range) < BLOCK_SIZE)
	{
		constexpr float MEDIAN_SLOPE_CUTOFF = 8.0f;
		constexpr int MAX_COMPACT = 2048;
		const int tid = (int)block.thread_rank();
		const int warp_id = tid >> 5;
		const int lane_id = tid & 31;

		__shared__ float2 collected_xy[BLOCK_SIZE];
		__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
		__shared__ float4 collected_ray_planes[BLOCK_SIZE];
		__shared__ uint16_t s_active_a[MAX_COMPACT];
		__shared__ uint16_t s_active_b[MAX_COMPACT];
		__shared__ uint32_t s_keep_mask[8];
		__shared__ int s_next_count;

		const bool use_compact = (max_contributor <= (uint32_t)MAX_COMPACT);
		int cur_len = (int)max_contributor;
		bool use_a = true;
		float T_front_perm = 1.0f;
		float T_lo = 1.0f;
		float T_hi = 1.0f;
		float T_p[MEDIAN_SPLIT + 1];

		for (int it = 0; it < median_split_iters; it++)
		{
			const float interval = (depth_max - depth_min) * (1.0f / (float)MEDIAN_SPLIT);
			const float ts_hi = depth_min + interval * (float)MEDIAN_SPLIT;
			const bool reuse_lo = (it > 0);
			const bool reuse_hi = (it > 0) && (ts_hi == depth_max);
			const int s_lo = reuse_lo ? 1 : 0;
			const int s_hi = reuse_hi ? (MEDIAN_SPLIT - 1) : MEDIAN_SPLIT;

			#pragma unroll
			for (int s = 0; s <= MEDIAN_SPLIT; s++)
				T_p[s] = T_front_perm;
			if (reuse_lo) T_p[0] = T_lo;
			if (reuse_hi) T_p[MEDIAN_SPLIT] = T_hi;

			if (use_compact && tid == 0)
				s_next_count = 0;
			if (use_compact)
				block.sync();

			const int n_rounds = (cur_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
			uint16_t* src_list = use_a ? s_active_a : s_active_b;
			uint16_t* dst_list = use_a ? s_active_b : s_active_a;

			int m_toDo = cur_len;
			for (int i = 0; i < n_rounds; i++, m_toDo -= BLOCK_SIZE)
			{
				const int progress = i * BLOCK_SIZE + tid;
				uint32_t my_gidx = 0;
				if (progress < cur_len)
				{
					my_gidx = (it == 0 || !use_compact) ? (uint32_t)progress : (uint32_t)src_list[progress];
					const int coll_id = point_list[range.x + my_gidx];
					collected_xy[tid] = points_xy_image[coll_id];
					collected_conic_opacity[tid] = conic_opacity[coll_id];
					collected_ray_planes[tid] = ray_planes[coll_id];
				}
				if (use_compact && tid < 8)
					s_keep_mask[tid] = 0u;
				block.sync();

				const int limit = min(BLOCK_SIZE, m_toDo);
				for (int j = 0; j < limit; j++)
				{
					const uint32_t g_idx = (it == 0 || !use_compact)
						? (uint32_t)(i * BLOCK_SIZE + j)
						: (uint32_t)src_list[i * BLOCK_SIZE + j];
					bool need_later = false;
					if (in_range && g_idx < last_contributor)
					{
						const float2 xy = collected_xy[j];
						const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
						const float4 con_o = collected_conic_opacity[j];
						const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
						if (!(power > 0.0f || power < -5.542f))
						{
							const float4 rp = collected_ray_planes[j];
							const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
							const float rsigma = rp.w;
							const bool behind_8s = (rsigma <= 0.0f)
								? (ts_hi <= t_peak)
								: ((ts_hi - t_peak) * rsigma <= -MEDIAN_SLOPE_CUTOFF);
							if (!behind_8s)
							{
								const float exp_p = FAST_EXP ? __expf(power) : exp(power);
								const float alpha = min(0.99f, con_o.w * exp_p);
								if (alpha >= 1.0f / 255.0f)
								{
									const float oma = 1.0f - alpha;
									const bool front_8s = (rsigma <= 0.0f)
										? (depth_min > t_peak)
										: ((depth_min - t_peak) * rsigma >= MEDIAN_SLOPE_CUTOFF);
									if (use_compact && front_8s)
									{
										// Strictly in front of depth_min by >= 8 sigma: permanent foreground!
										// Zero slope contribution and constant factor (1-alpha) for all future passes.
										T_front_perm *= oma;
										#pragma unroll
										for (int s = 0; s <= MEDIAN_SPLIT; s++)
											if (s >= s_lo && s <= s_hi) T_p[s] *= oma;
									}
									else
									{
										need_later = true;
										const bool behind_6s = (rsigma > 0.0f)
											&& ((ts_hi - t_peak) * rsigma <= -MEDIAN_GAUSS_CUTOFF);
										if (!behind_6s)
										{
											if (rsigma <= 0.0f)
											{
												#pragma unroll
												for (int s = 0; s <= MEDIAN_SPLIT; s++)
												{
													if (s >= s_lo && s <= s_hi)
													{
														const float ts = depth_min + interval * s;
														if (ts > t_peak) T_p[s] *= oma;
													}
												}
											}
											else
											{
												const float d_lo = (depth_min - t_peak) * rsigma;
												if (d_lo >= MEDIAN_GAUSS_CUTOFF)
												{
													#pragma unroll
													for (int s = 0; s <= MEDIAN_SPLIT; s++)
														if (s >= s_lo && s <= s_hi) T_p[s] *= oma;
												}
												else
												{
													#pragma unroll
													for (int s = 0; s <= MEDIAN_SPLIT; s++)
													{
														if (s < s_lo || s > s_hi) continue;
														const float ts = depth_min + interval * s;
														const float delta = (ts - t_peak) * rsigma;
														if (delta <= -MEDIAN_GAUSS_CUTOFF) continue;
														if (delta >= MEDIAN_GAUSS_CUTOFF) { T_p[s] *= oma; continue; }
														const float g = FAST_EXP ? __expf(-0.5f * delta * delta) : expf(-0.5f * delta * delta);
														const float omg = 1.0f - alpha * g;
														T_p[s] *= (ts > t_peak ? oma : omg) * rsqrtf(omg);
													}
												}
											}
										}
									}
								}
							}
						}
					}
					if (use_compact && __any_sync(0xffffffffu, need_later) && lane_id == 0)
						atomicOr(&s_keep_mask[j >> 5], 1u << (j & 31));
				}

				if (use_compact)
				{
					block.sync();
					// Compact surviving Gaussians from this round into dst_list (order preserved via single warp)
					if (warp_id == 0)
					{
						for (int w = 0; w < 8; w++)
						{
							const uint32_t m = s_keep_mask[w];
							if (!m) continue;
							const int j = (w << 5) | lane_id;
							const bool keep = (j < limit) && ((m >> lane_id) & 1u);
							const uint32_t ballot = __ballot_sync(0xffffffffu, keep);
							const int off = __popc(ballot & ((1u << lane_id) - 1u));
							const int base = s_next_count;
							if (keep)
							{
								const uint16_t orig = (it == 0)
									? (uint16_t)(i * BLOCK_SIZE + j)
									: src_list[i * BLOCK_SIZE + j];
								dst_list[base + off] = orig;
							}
							if (lane_id == 0)
								s_next_count = base + __popc(ballot);
							__syncwarp();
						}
					}
					block.sync();
				}
			}

			if (use_compact)
			{
				cur_len = s_next_count;
				use_a = !use_a;
			}
			if (it == 0)
				in_range = in_range && (T_p[0] >= 0.5f) && (T_p[MEDIAN_SPLIT] <= 0.5f);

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
			depth_min = depth_min + (float)start_id * interval;
			depth_max = depth_min + interval;
		}

		const float denom = T_lo - T_hi;
		const float w_max = (denom > 0.0f) ? __saturatef((T_lo - 0.5f) / denom) : 0.0f;
		t_med = in_range ? (w_max * depth_max + (1.0f - w_max) * depth_min) : 0.0f;

		// Walk 6 over compacted active list only!
		{
			uint16_t* src_list = use_a ? s_active_a : s_active_b;
			const int n_rounds = (cur_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
			int m_toDo = cur_len;
			for (int i = 0; i < n_rounds; i++, m_toDo -= BLOCK_SIZE)
			{
				const int progress = i * BLOCK_SIZE + tid;
				if (progress < cur_len)
				{
					const uint32_t g_idx = use_compact ? (uint32_t)src_list[progress] : (uint32_t)progress;
					const int coll_id = point_list[range.x + g_idx];
					collected_xy[tid] = points_xy_image[coll_id];
					collected_conic_opacity[tid] = conic_opacity[coll_id];
					collected_ray_planes[tid] = ray_planes[coll_id];
				}
				block.sync();
				const int limit = min(BLOCK_SIZE, m_toDo);
				for (int j = 0; in_range && j < limit; j++)
				{
					const uint32_t g_idx = use_compact
						? (uint32_t)src_list[i * BLOCK_SIZE + j]
						: (uint32_t)(i * BLOCK_SIZE + j);
					if (g_idx >= last_contributor) continue;
					const float2 xy = collected_xy[j];
					const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
					const float4 con_o = collected_conic_opacity[j];
					const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
					if (power > 0.0f || power < -5.542f) continue;
					const float4 rp = collected_ray_planes[j];
					const float rsigma = rp.w;
					if (rsigma <= 0.0f) continue;
					const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
					const float t_delta = (t_med - t_peak) * rsigma;
					const float abs_delta = fabsf(t_delta);
					if (abs_delta >= MEDIAN_SLOPE_CUTOFF) continue;
					const float exp_p = FAST_EXP ? __expf(power) : exp(power);
					const float alpha = min(0.99f, con_o.w * exp_p);
					if (alpha < 1.0f / 255.0f) continue;
					const float Gt = alpha * (FAST_EXP ? __expf(-0.5f * t_delta * t_delta) : expf(-0.5f * t_delta * t_delta));
					dTdt += -0.25f * Gt / (1.0f - Gt) * abs_delta * rsigma;
				}
			}
		}

		median_ok = in_range && (t_med > 0.0f) && (-dTdt > MEDIAN_MIN_SLOPE);
		if (!median_ok) { t_med = 0.0f; dTdt = 0.0f; }
	}

	if (inside)
	{
		out_median_depth[pix_id] = median_ok ? (t_med * dir_z_cam) : 0.0f;
		out_median_valid[pix_id] = median_ok ? 1.0f : 0.0f;
		median_t_buf[pix_id] = t_med;
		median_dTdt_buf[pix_id] = dTdt;
	}
}


// ---------------------------------------------------------------------------
// Direction 3 (gated: VCR_MEDIAN_SOLVER=1|2): 3-Walk Cached Hybrid Solver
// (GPT+CC consensus: Walks 0-2 narrow bracket 64x and cache <= 12 straddling
// Gaussians per pixel in 36 KiB transposed SMEM + T_front_cache; Passes 3-4
// and analytic Walk 6 solve 100% locally in SMEM via exact replay [SOLVER=1]
// or safeguarded bracketed Grid-Newton [SOLVER=2], with exact overflow fallback).
// ---------------------------------------------------------------------------
template <bool FAST_EXP, bool USE_NEWTON>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
medianDepthCachedSolverCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ dirs,
	const float4* __restrict__ conic_opacity,
	const float4* __restrict__ ray_planes,
	const float focal_x, const float focal_y,
	const float* __restrict__ final_T,
	const uint32_t* __restrict__ n_contrib,
	const uint32_t* __restrict__ max_contrib,
	float* __restrict__ out_median_depth,
	float* __restrict__ out_median_valid,
	float* __restrict__ median_t_buf,
	float* __restrict__ median_dTdt_buf,
	const uint32_t* __restrict__ sorted_tile_ids,
	const int median_split_iters)
{
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint32_t block_id = (sorted_tile_ids != nullptr)
		? sorted_tile_ids[block.group_index().x]
		: (block.group_index().y * horizontal_blocks + block.group_index().x);
	const uint32_t tile_x = block_id % horizontal_blocks;
	const uint32_t tile_y = block_id / horizontal_blocks;
	const uint2 pix = { tile_x * BLOCK_X + block.thread_index().x, tile_y * BLOCK_Y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x, (float)pix.y };
	const bool inside = pix.x < W && pix.y < H;

	float dir_z_cam = 1.0f;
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

	const uint2 range = ranges[block_id];
	const float T = inside ? final_T[pix_id] : 1.0f;
	const uint32_t last_contributor = inside ? n_contrib[pix_id] : 0;
	const float mDepthinit = inside ? median_t_buf[pix_id] : 0.0f;

	float depth_min = fmaxf(mDepthinit - MEDIAN_SAMPLE_RANGE, 0.f);
	float depth_max = fmaxf(mDepthinit + MEDIAN_SAMPLE_RANGE, 0.f);
	bool in_range = inside && (T <= MEDIAN_MIN_TRANSMITTANCE) && (last_contributor > 0);

	__shared__ uint32_t s_max_last;
	if (block.thread_rank() == 0) s_max_last = 0;
	block.sync();
	const uint32_t w_max_last = __reduce_max_sync(0xffffffffu, in_range ? last_contributor : 0u);
	if ((block.thread_rank() & 31) == 0) atomicMax(&s_max_last, w_max_last);
	block.sync();
	const uint32_t max_contributor = min((uint32_t)(range.y - range.x), min(max_contrib[block_id], s_max_last));
	const int m_rounds = ((int)max_contributor + BLOCK_SIZE - 1) / BLOCK_SIZE;

	float t_med = 0.0f;
	float dTdt = 0.0f;
	bool median_ok = false;

	if (max_contributor > 0 && __syncthreads_count(!in_range) < BLOCK_SIZE)
	{
		constexpr float MEDIAN_SLOPE_CUTOFF = 8.0f;
		constexpr int MAX_CACHED = 12; // 12 * 3 = 36 floats/thread = 36 KiB SMEM (+10 KiB staging = 46 KiB <= 48 KiB)
		constexpr int CACHE_PASS = 2;  // Populate cache on Walk 2 (width 0.05 -> 0.0125)
		const int tid = (int)block.thread_rank();

		__shared__ float2 collected_xy[BLOCK_SIZE];
		__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
		__shared__ float4 collected_ray_planes[BLOCK_SIZE];
		__shared__ float s_cache[MAX_CACHED * 3][BLOCK_SIZE];

		float T_lo = 1.0f;
		float T_hi = 1.0f;
		float T_p[MEDIAN_SPLIT + 1];
		float T_front_cache = 1.0f;
		int n_cached = 0;
		bool cache_overflow = false;

		const int global_passes = min(median_split_iters, CACHE_PASS + 1);
		for (int it = 0; it < global_passes; it++)
		{
			const float interval = (depth_max - depth_min) * (1.0f / (float)MEDIAN_SPLIT);
			const float ts_hi = depth_min + interval * (float)MEDIAN_SPLIT;
			const bool reuse_lo = (it > 0);
			const bool reuse_hi = (it > 0) && (ts_hi == depth_max);
			const int s_lo = reuse_lo ? 1 : 0;
			const int s_hi = reuse_hi ? (MEDIAN_SPLIT - 1) : MEDIAN_SPLIT;
			const bool record_cache = (it == CACHE_PASS);

			#pragma unroll
			for (int s = 0; s <= MEDIAN_SPLIT; s++) T_p[s] = 1.0f;
			if (reuse_lo) T_p[0] = T_lo;
			if (reuse_hi) T_p[MEDIAN_SPLIT] = T_hi;

			bool m_done = !in_range;
			int m_toDo = (int)max_contributor;
			uint32_t m_contrib = 0;
			for (int i = 0; i < m_rounds; i++, m_toDo -= BLOCK_SIZE)
			{
				if (m_rounds > 1)
				{
					if (__syncthreads_count(m_done) == BLOCK_SIZE) break;
				}
				if (it == 0 || m_rounds > 1)
				{
					const int progress = i * BLOCK_SIZE + tid;
					if (progress < (int)max_contributor)
					{
						const int coll_id = point_list[range.x + progress];
						collected_xy[tid] = points_xy_image[coll_id];
						collected_conic_opacity[tid] = conic_opacity[coll_id];
						collected_ray_planes[tid] = ray_planes[coll_id];
					}
					block.sync();
				}

				const int limit = min(BLOCK_SIZE, m_toDo);
				for (int j = 0; !m_done && j < limit; j++)
				{
					m_contrib++;
					m_done = m_contrib >= last_contributor;

					const float2 xy = collected_xy[j];
					const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
					const float4 con_o = collected_conic_opacity[j];
					const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
					if (power > 0.0f || power < -5.542f) continue;

					const float4 rp = collected_ray_planes[j];
					const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
					const float rsigma = rp.w;
					const float cut = record_cache ? MEDIAN_SLOPE_CUTOFF : MEDIAN_GAUSS_CUTOFF;
					if (rsigma <= 0.0f)
					{
						if (ts_hi <= t_peak) continue;
					}
					else
					{
						if ((ts_hi - t_peak) * rsigma <= -cut) continue;
					}

					const float exp_p = FAST_EXP ? __expf(power) : exp(power);
					const float alpha = min(0.99f, con_o.w * exp_p);
					if (alpha < 1.0f / 255.0f) continue;

					const float oma = 1.0f - alpha;
					if (record_cache && !cache_overflow)
					{
						const bool front_8s = (rsigma <= 0.0f)
							? (depth_min > t_peak)
							: ((depth_min - t_peak) * rsigma >= MEDIAN_SLOPE_CUTOFF);
						if (front_8s)
						{
							T_front_cache *= oma;
						}
						else if (n_cached < MAX_CACHED)
						{
							s_cache[3 * n_cached + 0][tid] = alpha;
							s_cache[3 * n_cached + 1][tid] = t_peak;
							s_cache[3 * n_cached + 2][tid] = rsigma;
							n_cached++;
						}
						else
						{
							cache_overflow = true;
						}
					}

					if (rsigma <= 0.0f)
					{
						if (depth_min > t_peak)
						{
							#pragma unroll
							for (int s = 0; s <= MEDIAN_SPLIT; s++)
								if (s >= s_lo && s <= s_hi) T_p[s] *= oma;
						}
						else
						{
							#pragma unroll
							for (int s = 0; s <= MEDIAN_SPLIT; s++)
							{
								if (s >= s_lo && s <= s_hi)
								{
									const float ts = depth_min + interval * s;
									if (ts > t_peak) T_p[s] *= oma;
								}
							}
						}
					}
					else
					{
						if ((ts_hi - t_peak) * rsigma <= -MEDIAN_GAUSS_CUTOFF) continue;
						const float d_lo = (depth_min - t_peak) * rsigma;
						if (d_lo >= MEDIAN_GAUSS_CUTOFF)
						{
							#pragma unroll
							for (int s = 0; s <= MEDIAN_SPLIT; s++)
								if (s >= s_lo && s <= s_hi) T_p[s] *= oma;
						}
						else
						{
							#pragma unroll
							for (int s = 0; s <= MEDIAN_SPLIT; s++)
							{
								if (s < s_lo || s > s_hi) continue;
								const float ts = depth_min + interval * s;
								const float delta = (ts - t_peak) * rsigma;
								if (delta <= -MEDIAN_GAUSS_CUTOFF) continue;
								if (delta >= MEDIAN_GAUSS_CUTOFF) { T_p[s] *= oma; continue; }
								const float g = FAST_EXP ? __expf(-0.5f * delta * delta) : expf(-0.5f * delta * delta);
								const float omg = 1.0f - alpha * g;
								T_p[s] *= (ts > t_peak ? oma : omg) * rsqrtf(omg);
							}
						}
					}
				}
			}

			if (it == 0)
				in_range = in_range && (T_p[0] >= 0.5f) && (T_p[MEDIAN_SPLIT] <= 0.5f);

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
			depth_min = depth_min + (float)start_id * interval;
			depth_max = depth_min + interval;
		}

		// Local SMEM solve for all non-overflowing pixels (ZERO global tile walks!)
		const bool can_local = in_range && !cache_overflow && (median_split_iters == 5);
		if (can_local)
		{
			if (!USE_NEWTON)
			{
				// P1: Exact local replay of Passes 3 & 4 from s_cache
				for (int it = CACHE_PASS + 1; it < median_split_iters; it++)
				{
					const float interval = (depth_max - depth_min) * (1.0f / (float)MEDIAN_SPLIT);
					const float ts_hi = depth_min + interval * (float)MEDIAN_SPLIT;
					const bool reuse_hi = (ts_hi == depth_max);
					const int s_hi = reuse_hi ? (MEDIAN_SPLIT - 1) : MEDIAN_SPLIT;
					#pragma unroll
					for (int s = 1; s <= MEDIAN_SPLIT; s++) T_p[s] = T_front_cache;
					T_p[0] = T_lo;
					if (reuse_hi) T_p[MEDIAN_SPLIT] = T_hi;

					for (int c = 0; c < n_cached; c++)
					{
						const float alpha = s_cache[3 * c + 0][tid];
						const float t_peak = s_cache[3 * c + 1][tid];
						const float rsigma = s_cache[3 * c + 2][tid];
						const float oma = 1.0f - alpha;
						if (rsigma <= 0.0f)
						{
							if (ts_hi <= t_peak) continue;
							if (depth_min > t_peak)
							{
								#pragma unroll
								for (int s = 1; s <= MEDIAN_SPLIT; s++)
									if (s <= s_hi) T_p[s] *= oma;
							}
							else
							{
								#pragma unroll
								for (int s = 1; s <= MEDIAN_SPLIT; s++)
									if (s <= s_hi && (depth_min + interval * s) > t_peak) T_p[s] *= oma;
							}
						}
						else
						{
							if ((ts_hi - t_peak) * rsigma <= -MEDIAN_GAUSS_CUTOFF) continue;
							if ((depth_min - t_peak) * rsigma >= MEDIAN_GAUSS_CUTOFF)
							{
								#pragma unroll
								for (int s = 1; s <= MEDIAN_SPLIT; s++)
									if (s <= s_hi) T_p[s] *= oma;
							}
							else
							{
								#pragma unroll
								for (int s = 1; s <= MEDIAN_SPLIT; s++)
								{
									if (s > s_hi) continue;
									const float ts = depth_min + interval * s;
									const float delta = (ts - t_peak) * rsigma;
									if (delta <= -MEDIAN_GAUSS_CUTOFF) continue;
									if (delta >= MEDIAN_GAUSS_CUTOFF) { T_p[s] *= oma; continue; }
									const float g = FAST_EXP ? __expf(-0.5f * delta * delta) : expf(-0.5f * delta * delta);
									const float omg = 1.0f - alpha * g;
									T_p[s] *= (ts > t_peak ? oma : omg) * rsqrtf(omg);
								}
							}
						}
					}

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
					depth_min = depth_min + (float)start_id * interval;
					depth_max = depth_min + interval;
				}
			}
			else
			{
				// P2: Safeguarded Bracketed Grid-Newton over the 16-bin reference sub-grid
				const float L0 = depth_min;
				const float H0 = depth_max;
				const float dx = (H0 - L0) * (1.0f / 16.0f);
				int lo = 0, hi = 16;
				int remaining = 6;
				const float d_init = T_lo - T_hi;
				float proposal = (d_init > 0.0f) ? (L0 + __saturatef((T_lo - 0.5f) / d_init) * (H0 - L0)) : NAN;

				while (hi - lo > 1)
				{
					const int mid = (lo + hi) >> 1;
					int k = mid;
					if (isfinite(proposal) && proposal > (L0 + lo * dx) && proposal < (L0 + hi * dx))
					{
						k = __float2int_rn((proposal - L0) / fmaxf(dx, 1e-12f));
						k = max(lo + 1, min(hi - 1, k));
					}
					const int budget = 1 << max(remaining - 1, 0);
					if (max(k - lo, hi - k) > budget)
						k = mid;

					const float x = L0 + (float)k * dx;
					float Tx = T_front_cache;
					float Sx = 0.0f;
					for (int c = 0; c < n_cached; c++)
					{
						const float alpha = s_cache[3 * c + 0][tid];
						const float t_peak = s_cache[3 * c + 1][tid];
						const float rsigma = s_cache[3 * c + 2][tid];
						const float oma = 1.0f - alpha;
						if (rsigma <= 0.0f)
						{
							if (x > t_peak) Tx *= oma;
						}
						else
						{
							const float delta = (x - t_peak) * rsigma;
							if (delta <= -MEDIAN_GAUSS_CUTOFF) continue;
							if (delta >= MEDIAN_GAUSS_CUTOFF) { Tx *= oma; continue; }
							const float g = FAST_EXP ? __expf(-0.5f * delta * delta) : expf(-0.5f * delta * delta);
							const float Gt = alpha * g;
							const float omg = 1.0f - Gt;
							Tx *= (x > t_peak ? oma : omg) * rsqrtf(omg);
							Sx += 0.5f * (Gt / omg) * fabsf(delta) * rsigma;
						}
					}
					if (Tx >= 0.5f) { lo = k; T_lo = Tx; }
					else { hi = k; T_hi = Tx; }

					proposal = NAN;
					if (isfinite(Tx) && Tx > 0.0f && isfinite(Sx) && Sx > MEDIAN_MIN_SLOPE)
					{
						const float y = x + (Tx - 0.5f) / (Tx * Sx);
						if (y > (L0 + lo * dx) && y < (L0 + hi * dx))
							proposal = y;
					}
					remaining--;
				}
				depth_min = L0 + (float)lo * dx;
				depth_max = L0 + (float)hi * dx;
			}

			const float denom = T_lo - T_hi;
			const float w_max = (denom > 0.0f) ? __saturatef((T_lo - 0.5f) / denom) : 0.0f;
			t_med = w_max * depth_max + (1.0f - w_max) * depth_min;

			// Local analytic slope dT/dt from s_cache (ZERO global tile walk!)
			for (int c = 0; c < n_cached; c++)
			{
				const float rsigma = s_cache[3 * c + 2][tid];
				if (rsigma <= 0.0f) continue;
				const float t_peak = s_cache[3 * c + 1][tid];
				const float t_delta = (t_med - t_peak) * rsigma;
				const float abs_delta = fabsf(t_delta);
				if (abs_delta >= MEDIAN_SLOPE_CUTOFF) continue;
				const float alpha = s_cache[3 * c + 0][tid];
				const float Gt = alpha * (FAST_EXP ? __expf(-0.5f * t_delta * t_delta) : expf(-0.5f * t_delta * t_delta));
				dTdt += -0.25f * Gt / (1.0f - Gt) * abs_delta * rsigma;
			}
		}

		// Exact overflow fallback: only executes if >=1 in-range pixel in the CTA exceeded 12 straddlers
		const bool need_fallback = in_range && !can_local;
		if (__syncthreads_count(need_fallback) > 0)
		{
			for (int it = global_passes; it < median_split_iters; it++)
			{
				const float interval = (depth_max - depth_min) * (1.0f / (float)MEDIAN_SPLIT);
				const float ts_hi = depth_min + interval * (float)MEDIAN_SPLIT;
				const bool reuse_hi = (ts_hi == depth_max);
				const int s_hi = reuse_hi ? (MEDIAN_SPLIT - 1) : MEDIAN_SPLIT;
				#pragma unroll
				for (int s = 1; s <= MEDIAN_SPLIT; s++) T_p[s] = 1.0f;
				T_p[0] = T_lo;
				if (reuse_hi) T_p[MEDIAN_SPLIT] = T_hi;

				bool m_done = !need_fallback;
				int m_toDo = (int)max_contributor;
				uint32_t m_contrib = 0;
				for (int i = 0; i < m_rounds; i++, m_toDo -= BLOCK_SIZE)
				{
					if (m_rounds > 1)
					{
						if (__syncthreads_count(m_done) == BLOCK_SIZE) break;
						const int progress = i * BLOCK_SIZE + tid;
						if (progress < (int)max_contributor)
						{
							const int coll_id = point_list[range.x + progress];
							collected_xy[tid] = points_xy_image[coll_id];
							collected_conic_opacity[tid] = conic_opacity[coll_id];
							collected_ray_planes[tid] = ray_planes[coll_id];
						}
						block.sync();
					}
					for (int j = 0; !m_done && j < min(BLOCK_SIZE, m_toDo); j++)
					{
						m_contrib++;
						m_done = m_contrib >= last_contributor;
						const float2 xy = collected_xy[j];
						const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
						const float4 con_o = collected_conic_opacity[j];
						const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
						if (power > 0.0f || power < -5.542f) continue;
						const float4 rp = collected_ray_planes[j];
						const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
						const float rsigma = rp.w;
						if (rsigma <= 0.0f) { if (ts_hi <= t_peak) continue; }
						else { if ((ts_hi - t_peak) * rsigma <= -MEDIAN_GAUSS_CUTOFF) continue; }
						const float exp_p = FAST_EXP ? __expf(power) : exp(power);
						const float alpha = min(0.99f, con_o.w * exp_p);
						if (alpha < 1.0f / 255.0f) continue;
						const float oma = 1.0f - alpha;
						if (rsigma <= 0.0f)
						{
							#pragma unroll
							for (int s = 1; s <= MEDIAN_SPLIT; s++)
								if (s <= s_hi && (depth_min + interval * s) > t_peak) T_p[s] *= oma;
						}
						else
						{
							const float d_lo = (depth_min - t_peak) * rsigma;
							if (d_lo >= MEDIAN_GAUSS_CUTOFF)
							{
								#pragma unroll
								for (int s = 1; s <= MEDIAN_SPLIT; s++)
									if (s <= s_hi) T_p[s] *= oma;
							}
							else
							{
								#pragma unroll
								for (int s = 1; s <= MEDIAN_SPLIT; s++)
								{
									if (s > s_hi) continue;
									const float ts = depth_min + interval * s;
									const float delta = (ts - t_peak) * rsigma;
									if (delta <= -MEDIAN_GAUSS_CUTOFF) continue;
									if (delta >= MEDIAN_GAUSS_CUTOFF) { T_p[s] *= oma; continue; }
									const float g = FAST_EXP ? __expf(-0.5f * delta * delta) : expf(-0.5f * delta * delta);
									const float omg = 1.0f - alpha * g;
									T_p[s] *= (ts > t_peak ? oma : omg) * rsqrtf(omg);
								}
							}
						}
					}
				}
				if (need_fallback)
				{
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
					depth_min = depth_min + (float)start_id * interval;
					depth_max = depth_min + interval;
				}
			}

			if (need_fallback)
			{
				const float denom = T_lo - T_hi;
				const float w_max = (denom > 0.0f) ? __saturatef((T_lo - 0.5f) / denom) : 0.0f;
				t_med = w_max * depth_max + (1.0f - w_max) * depth_min;
			}

			bool m_done = !need_fallback;
			int m_toDo = (int)max_contributor;
			uint32_t m_contrib = 0;
			for (int i = 0; i < m_rounds; i++, m_toDo -= BLOCK_SIZE)
			{
				if (m_rounds > 1)
				{
					if (__syncthreads_count(m_done) == BLOCK_SIZE) break;
					const int progress = i * BLOCK_SIZE + tid;
					if (progress < (int)max_contributor)
					{
						const int coll_id = point_list[range.x + progress];
						collected_xy[tid] = points_xy_image[coll_id];
						collected_conic_opacity[tid] = conic_opacity[coll_id];
						collected_ray_planes[tid] = ray_planes[coll_id];
					}
					block.sync();
				}
				for (int j = 0; !m_done && j < min(BLOCK_SIZE, m_toDo); j++)
				{
					m_contrib++;
					m_done = m_contrib >= last_contributor;
					const float2 xy = collected_xy[j];
					const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
					const float4 con_o = collected_conic_opacity[j];
					const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
					if (power > 0.0f || power < -5.542f) continue;
					const float4 rp = collected_ray_planes[j];
					const float rsigma = rp.w;
					if (rsigma <= 0.0f) continue;
					const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
					const float t_delta = (t_med - t_peak) * rsigma;
					const float abs_delta = fabsf(t_delta);
					if (abs_delta >= MEDIAN_SLOPE_CUTOFF) continue;
					const float exp_p = FAST_EXP ? __expf(power) : exp(power);
					const float alpha = min(0.99f, con_o.w * exp_p);
					if (alpha < 1.0f / 255.0f) continue;
					const float Gt = alpha * (FAST_EXP ? __expf(-0.5f * t_delta * t_delta) : expf(-0.5f * t_delta * t_delta));
					dTdt += -0.25f * Gt / (1.0f - Gt) * abs_delta * rsigma;
				}
			}
		}

		median_ok = in_range && (t_med > 0.0f) && (-dTdt > MEDIAN_MIN_SLOPE);
		if (!median_ok) { t_med = 0.0f; dTdt = 0.0f; }
	}

	if (inside)
	{
		out_median_depth[pix_id] = median_ok ? (t_med * dir_z_cam) : 0.0f;
		out_median_valid[pix_id] = median_ok ? 1.0f : 0.0f;
		median_t_buf[pix_id] = t_med;
		median_dTdt_buf[pix_id] = dTdt;
	}
}

// ---------------------------------------------------------------------------
// Direction 3B (gated: VCR_MEDIAN_SOLVER=3|4): 4-Walk Wide-Radix Solver + Warp 1-bit Bitmap
// Cuts 6 global tile walks down to 4 walks (8 -> 8 -> LAST_SPLIT + analytic Walk 4)
// with ZERO CTA overflow and 26.6 KiB SMEM (full Hopper occupancy):
//   SOLVER=3 (LAST_SPLIT=16): 8 * 8 * 16 = 1024 exact reference grid resolution!
//   SOLVER=4 (LAST_SPLIT=8):  8 * 8 * 8  = 512 grid resolution (<= 64 regs).
// ---------------------------------------------------------------------------
template <bool FAST_EXP, int LAST_SPLIT>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
medianDepthFastWalkCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points_xy_image,
	const float* __restrict__ dirs,
	const float4* __restrict__ conic_opacity,
	const float4* __restrict__ ray_planes,
	const float focal_x, const float focal_y,
	const float* __restrict__ final_T,
	const uint32_t* __restrict__ n_contrib,
	const uint32_t* __restrict__ max_contrib,
	float* __restrict__ out_median_depth,
	float* __restrict__ out_median_valid,
	float* __restrict__ median_t_buf,
	float* __restrict__ median_dTdt_buf,
	const uint32_t* __restrict__ sorted_tile_ids,
	const int /*median_split_iters*/)
{
	auto block = cg::this_thread_block();
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	const uint32_t block_id = (sorted_tile_ids != nullptr)
		? sorted_tile_ids[block.group_index().x]
		: (block.group_index().y * horizontal_blocks + block.group_index().x);
	const uint32_t tile_x = block_id % horizontal_blocks;
	const uint32_t tile_y = block_id / horizontal_blocks;
	const uint2 pix = { tile_x * BLOCK_X + block.thread_index().x, tile_y * BLOCK_Y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x, (float)pix.y };
	const bool inside = pix.x < W && pix.y < H;

	float dir_z_cam = 1.0f;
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

	const uint2 range = ranges[block_id];
	const float T = inside ? final_T[pix_id] : 1.0f;
	const uint32_t last_contributor = inside ? n_contrib[pix_id] : 0;
	const float mDepthinit = inside ? median_t_buf[pix_id] : 0.0f;

	float depth_min = fmaxf(mDepthinit - MEDIAN_SAMPLE_RANGE, 0.f);
	float depth_max = fmaxf(mDepthinit + MEDIAN_SAMPLE_RANGE, 0.f);
	bool in_range = inside && (T <= MEDIAN_MIN_TRANSMITTANCE) && (last_contributor > 0);

	__shared__ uint32_t s_max_last;
	if (block.thread_rank() == 0) s_max_last = 0;
	block.sync();
	const uint32_t w_max_last = __reduce_max_sync(0xffffffffu, in_range ? last_contributor : 0u);
	if ((block.thread_rank() & 31) == 0) atomicMax(&s_max_last, w_max_last);
	block.sync();
	const uint32_t max_contributor = min((uint32_t)(range.y - range.x), min(max_contrib[block_id], s_max_last));
	const int m_rounds = ((int)max_contributor + BLOCK_SIZE - 1) / BLOCK_SIZE;

	float t_med = 0.0f;
	float dTdt = 0.0f;
	bool median_ok = false;

	if (max_contributor > 0 && __syncthreads_count(!in_range) < BLOCK_SIZE)
	{
		constexpr float MEDIAN_SLOPE_CUTOFF = 8.0f;
		constexpr int BITMAP_MAX_GAUSSIANS = 16384;
		constexpr int BITMAP_WORDS_PER_WARP = BITMAP_MAX_GAUSSIANS / 32;
		const int tid = (int)block.thread_rank();
		const int warp_id = tid >> 5;
		const int lane_id = tid & 31;

		__shared__ float2 collected_xy[BLOCK_SIZE];
		__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
		__shared__ float4 collected_ray_planes[BLOCK_SIZE];
		__shared__ uint32_t s_warp_bitmap[BLOCK_SIZE / 32][BITMAP_WORDS_PER_WARP];

		float T_lo = 1.0f;
		float T_hi = 1.0f;

		// Walks 0 & 1: 8-way subdivision (0.8 -> 0.1 -> 0.0125)
		{
			float T_p[9];
			for (int it = 0; it < 2; it++)
			{
				const float interval = (depth_max - depth_min) * 0.125f;
				const float ts_hi = depth_min + interval * 8.0f;
				const bool reuse_lo = (it > 0);
				const bool reuse_hi = (it > 0) && (ts_hi == depth_max);
				const int s_lo = reuse_lo ? 1 : 0;
				const int s_hi = reuse_hi ? 7 : 8;

				#pragma unroll
				for (int s = 0; s <= 8; s++) T_p[s] = 1.0f;
				if (reuse_lo) T_p[0] = T_lo;
				if (reuse_hi) T_p[8] = T_hi;

				int m_toDo = (int)max_contributor;
				for (int i = 0; i < m_rounds; i++, m_toDo -= BLOCK_SIZE)
				{
					const uint32_t g_base = (uint32_t)(i * BLOCK_SIZE);
					if (m_rounds > 1)
					{
						const bool done_round = (!in_range) || (g_base >= last_contributor);
						if (__syncthreads_count(done_round) == BLOCK_SIZE) break;
					}
					if (it == 0 || m_rounds > 1)
					{
						const int progress = (int)g_base + tid;
						if (progress < (int)max_contributor)
						{
							const int coll_id = point_list[range.x + progress];
							collected_xy[tid] = points_xy_image[coll_id];
							collected_conic_opacity[tid] = conic_opacity[coll_id];
							collected_ray_planes[tid] = ray_planes[coll_id];
						}
						block.sync();
					}

					const int limit = min(BLOCK_SIZE, m_toDo);
					const bool use_bmp_round = (g_base < (uint32_t)BITMAP_MAX_GAUSSIANS);

					if (it == 0 && use_bmp_round)
					{
						const int n_words = (limit + 31) >> 5;
						for (int w = 0; w < n_words; w++)
						{
							const int j_base = w << 5;
							const int j_end = min(32, limit - j_base);
							uint32_t word_mask = 0u;
							for (int b = 0; b < j_end; b++)
							{
								const int j = j_base + b;
								const uint32_t g_idx = g_base + (uint32_t)j;
								bool hit_bmp = false;
								if (in_range && g_idx < last_contributor)
								{
									const float2 xy = collected_xy[j];
									const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
									const float4 con_o = collected_conic_opacity[j];
									const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
									if (!(power > 0.0f || power < -5.542f))
									{
										const float4 rp = collected_ray_planes[j];
										const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
										const float rsigma = rp.w;
										const bool behind_8s = (rsigma <= 0.0f)
											? (ts_hi <= t_peak)
											: ((ts_hi - t_peak) * rsigma <= -MEDIAN_SLOPE_CUTOFF);
										if (!behind_8s)
										{
											hit_bmp = true;
											const bool behind_6s = (rsigma > 0.0f)
												&& ((ts_hi - t_peak) * rsigma <= -MEDIAN_GAUSS_CUTOFF);
											if (!behind_6s)
											{
												const float exp_p = FAST_EXP ? __expf(power) : exp(power);
												const float alpha = min(0.99f, con_o.w * exp_p);
												if (alpha >= 1.0f / 255.0f)
												{
													const float oma = 1.0f - alpha;
													if (rsigma <= 0.0f)
													{
														if (depth_min > t_peak)
														{
															#pragma unroll
															for (int s = 0; s <= 8; s++) T_p[s] *= oma;
														}
														else
														{
															#pragma unroll
															for (int s = 0; s <= 8; s++)
																if ((depth_min + interval * s) > t_peak) T_p[s] *= oma;
														}
													}
													else if ((depth_min - t_peak) * rsigma >= MEDIAN_GAUSS_CUTOFF)
													{
														#pragma unroll
														for (int s = 0; s <= 8; s++) T_p[s] *= oma;
													}
													else
													{
														#pragma unroll
														for (int s = 0; s <= 8; s++)
														{
															const float ts = depth_min + interval * s;
															const float delta = (ts - t_peak) * rsigma;
															if (delta <= -MEDIAN_GAUSS_CUTOFF) continue;
															if (delta >= MEDIAN_GAUSS_CUTOFF) { T_p[s] *= oma; continue; }
															const float g = FAST_EXP ? __expf(-0.5f * delta * delta) : expf(-0.5f * delta * delta);
															const float omg = 1.0f - alpha * g;
															T_p[s] *= (ts > t_peak ? oma : omg) * rsqrtf(omg);
														}
													}
												}
											}
										}
									}
								}
								if (__any_sync(0xffffffffu, hit_bmp)) word_mask |= (1u << b);
							}
							if (lane_id == 0) s_warp_bitmap[warp_id][i * 8 + w] = word_mask;
						}
						if (lane_id == 0)
							for (int w = n_words; w < 8; w++) s_warp_bitmap[warp_id][i * 8 + w] = 0u;
					}
					else if (it > 0 && use_bmp_round)
					{
						if (in_range && g_base < last_contributor)
						{
							const int n_words = (limit + 31) >> 5;
							for (int w = 0; w < n_words; w++)
							{
								uint32_t mask = s_warp_bitmap[warp_id][i * 8 + w];
								while (mask)
								{
									const int b = __ffs(mask) - 1;
									mask &= mask - 1;
									const int j = (w << 5) | b;
									if (g_base + (uint32_t)j >= last_contributor) break;
									const float2 xy = collected_xy[j];
									const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
									const float4 con_o = collected_conic_opacity[j];
									const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
									if (power > 0.0f || power < -5.542f) continue;
									const float4 rp = collected_ray_planes[j];
									const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
									const float rsigma = rp.w;
									if (rsigma <= 0.0f) { if (ts_hi <= t_peak) continue; }
									else { if ((ts_hi - t_peak) * rsigma <= -MEDIAN_GAUSS_CUTOFF) continue; }
									const float exp_p = FAST_EXP ? __expf(power) : exp(power);
									const float alpha = min(0.99f, con_o.w * exp_p);
									if (alpha < 1.0f / 255.0f) continue;
									const float oma = 1.0f - alpha;
									if (rsigma <= 0.0f)
									{
										if (depth_min > t_peak)
										{
											#pragma unroll
											for (int s = 1; s <= 8; s++) if (s <= s_hi) T_p[s] *= oma;
										}
										else
										{
											#pragma unroll
											for (int s = 1; s <= 8; s++)
												if (s <= s_hi && (depth_min + interval * s) > t_peak) T_p[s] *= oma;
										}
									}
									else if ((depth_min - t_peak) * rsigma >= MEDIAN_GAUSS_CUTOFF)
									{
										#pragma unroll
										for (int s = 1; s <= 8; s++) if (s <= s_hi) T_p[s] *= oma;
									}
									else
									{
										#pragma unroll
										for (int s = 1; s <= 8; s++)
										{
											if (s > s_hi) continue;
											const float ts = depth_min + interval * s;
											const float delta = (ts - t_peak) * rsigma;
											if (delta <= -MEDIAN_GAUSS_CUTOFF) continue;
											if (delta >= MEDIAN_GAUSS_CUTOFF) { T_p[s] *= oma; continue; }
											const float g = FAST_EXP ? __expf(-0.5f * delta * delta) : expf(-0.5f * delta * delta);
											const float omg = 1.0f - alpha * g;
											T_p[s] *= (ts > t_peak ? oma : omg) * rsqrtf(omg);
										}
									}
								}
							}
						}
					}
					else
					{
						for (int j = 0; in_range && j < limit; j++)
						{
							if (g_base + (uint32_t)j >= last_contributor) break;
							const float2 xy = collected_xy[j];
							const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
							const float4 con_o = collected_conic_opacity[j];
							const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
							if (power > 0.0f || power < -5.542f) continue;
							const float4 rp = collected_ray_planes[j];
							const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
							const float rsigma = rp.w;
							if (rsigma <= 0.0f) { if (ts_hi <= t_peak) continue; }
							else { if ((ts_hi - t_peak) * rsigma <= -MEDIAN_GAUSS_CUTOFF) continue; }
							const float exp_p = FAST_EXP ? __expf(power) : exp(power);
							const float alpha = min(0.99f, con_o.w * exp_p);
							if (alpha < 1.0f / 255.0f) continue;
							const float oma = 1.0f - alpha;
							if (rsigma <= 0.0f)
							{
								#pragma unroll
								for (int s = 0; s <= 8; s++)
									if (s >= s_lo && s <= s_hi && (depth_min + interval * s) > t_peak) T_p[s] *= oma;
							}
							else if ((depth_min - t_peak) * rsigma >= MEDIAN_GAUSS_CUTOFF)
							{
								#pragma unroll
								for (int s = 0; s <= 8; s++) if (s >= s_lo && s <= s_hi) T_p[s] *= oma;
							}
							else
							{
								#pragma unroll
								for (int s = 0; s <= 8; s++)
								{
									if (s < s_lo || s > s_hi) continue;
									const float ts = depth_min + interval * s;
									const float delta = (ts - t_peak) * rsigma;
									if (delta <= -MEDIAN_GAUSS_CUTOFF) continue;
									if (delta >= MEDIAN_GAUSS_CUTOFF) { T_p[s] *= oma; continue; }
									const float g = FAST_EXP ? __expf(-0.5f * delta * delta) : expf(-0.5f * delta * delta);
									const float omg = 1.0f - alpha * g;
									T_p[s] *= (ts > t_peak ? oma : omg) * rsqrtf(omg);
								}
							}
						}
					}
				}

				if (it == 0)
				{
					__syncwarp();
					in_range = in_range && (T_p[0] >= 0.5f) && (T_p[8] <= 0.5f);
				}

				int start_id = 0;
				T_lo = T_p[0];
				T_hi = T_p[1];
				#pragma unroll
				for (int p = 1; p < 8; p++)
				{
					const bool take = (T_p[p] >= 0.5f);
					T_lo = take ? T_p[p] : T_lo;
					T_hi = take ? T_p[p + 1] : T_hi;
					start_id = take ? p : start_id;
				}
				depth_min = depth_min + (float)start_id * interval;
				depth_max = depth_min + interval;
			}
		}

		// Walk 2: LAST_SPLIT-way subdivision (8 -> 512 total, 16 -> 1024 exact total)
		{
			float T_p[LAST_SPLIT + 1];
			const float interval = (depth_max - depth_min) * (1.0f / (float)LAST_SPLIT);
			const float ts_hi = depth_min + interval * (float)LAST_SPLIT;
			const bool reuse_hi = (ts_hi == depth_max);
			const int s_hi = reuse_hi ? (LAST_SPLIT - 1) : LAST_SPLIT;

			#pragma unroll
			for (int s = 1; s <= LAST_SPLIT; s++) T_p[s] = 1.0f;
			T_p[0] = T_lo;
			if (reuse_hi) T_p[LAST_SPLIT] = T_hi;

			int m_toDo = (int)max_contributor;
			for (int i = 0; i < m_rounds; i++, m_toDo -= BLOCK_SIZE)
			{
				const uint32_t g_base = (uint32_t)(i * BLOCK_SIZE);
				if (m_rounds > 1)
				{
					const bool done_round = (!in_range) || (g_base >= last_contributor);
					if (__syncthreads_count(done_round) == BLOCK_SIZE) break;
					const int progress = (int)g_base + tid;
					if (progress < (int)max_contributor)
					{
						const int coll_id = point_list[range.x + progress];
						collected_xy[tid] = points_xy_image[coll_id];
						collected_conic_opacity[tid] = conic_opacity[coll_id];
						collected_ray_planes[tid] = ray_planes[coll_id];
					}
					block.sync();
				}

				const int limit = min(BLOCK_SIZE, m_toDo);
				if (g_base < (uint32_t)BITMAP_MAX_GAUSSIANS)
				{
					if (in_range && g_base < last_contributor)
					{
						const int n_words = (limit + 31) >> 5;
						for (int w = 0; w < n_words; w++)
						{
							uint32_t mask = s_warp_bitmap[warp_id][i * 8 + w];
							while (mask)
							{
								const int b = __ffs(mask) - 1;
								mask &= mask - 1;
								const int j = (w << 5) | b;
								if (g_base + (uint32_t)j >= last_contributor) break;
								const float2 xy = collected_xy[j];
								const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
								const float4 con_o = collected_conic_opacity[j];
								const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
								if (power > 0.0f || power < -5.542f) continue;
								const float4 rp = collected_ray_planes[j];
								const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
								const float rsigma = rp.w;
								if (rsigma <= 0.0f) { if (ts_hi <= t_peak) continue; }
								else { if ((ts_hi - t_peak) * rsigma <= -MEDIAN_GAUSS_CUTOFF) continue; }
								const float exp_p = FAST_EXP ? __expf(power) : exp(power);
								const float alpha = min(0.99f, con_o.w * exp_p);
								if (alpha < 1.0f / 255.0f) continue;
								const float oma = 1.0f - alpha;
								if (rsigma <= 0.0f)
								{
									if (depth_min > t_peak)
									{
										#pragma unroll
										for (int s = 1; s <= LAST_SPLIT; s++) if (s <= s_hi) T_p[s] *= oma;
									}
									else
									{
										#pragma unroll
										for (int s = 1; s <= LAST_SPLIT; s++)
											if (s <= s_hi && (depth_min + interval * s) > t_peak) T_p[s] *= oma;
									}
								}
								else if ((depth_min - t_peak) * rsigma >= MEDIAN_GAUSS_CUTOFF)
								{
									#pragma unroll
									for (int s = 1; s <= LAST_SPLIT; s++) if (s <= s_hi) T_p[s] *= oma;
								}
								else
								{
									#pragma unroll
									for (int s = 1; s <= LAST_SPLIT; s++)
									{
										if (s > s_hi) continue;
										const float ts = depth_min + interval * s;
										const float delta = (ts - t_peak) * rsigma;
										if (delta <= -MEDIAN_GAUSS_CUTOFF) continue;
										if (delta >= MEDIAN_GAUSS_CUTOFF) { T_p[s] *= oma; continue; }
										const float g = FAST_EXP ? __expf(-0.5f * delta * delta) : expf(-0.5f * delta * delta);
										const float omg = 1.0f - alpha * g;
										T_p[s] *= (ts > t_peak ? oma : omg) * rsqrtf(omg);
									}
								}
							}
						}
					}
				}
				else
				{
					for (int j = 0; in_range && j < limit; j++)
					{
						if (g_base + (uint32_t)j >= last_contributor) break;
						const float2 xy = collected_xy[j];
						const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
						const float4 con_o = collected_conic_opacity[j];
						const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
						if (power > 0.0f || power < -5.542f) continue;
						const float4 rp = collected_ray_planes[j];
						const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
						const float rsigma = rp.w;
						if (rsigma <= 0.0f) { if (ts_hi <= t_peak) continue; }
						else { if ((ts_hi - t_peak) * rsigma <= -MEDIAN_GAUSS_CUTOFF) continue; }
						const float exp_p = FAST_EXP ? __expf(power) : exp(power);
						const float alpha = min(0.99f, con_o.w * exp_p);
						if (alpha < 1.0f / 255.0f) continue;
						const float oma = 1.0f - alpha;
						if (rsigma <= 0.0f)
						{
							#pragma unroll
							for (int s = 1; s <= LAST_SPLIT; s++)
								if (s <= s_hi && (depth_min + interval * s) > t_peak) T_p[s] *= oma;
						}
						else if ((depth_min - t_peak) * rsigma >= MEDIAN_GAUSS_CUTOFF)
						{
							#pragma unroll
							for (int s = 1; s <= LAST_SPLIT; s++) if (s <= s_hi) T_p[s] *= oma;
						}
						else
						{
							#pragma unroll
							for (int s = 1; s <= LAST_SPLIT; s++)
							{
								if (s > s_hi) continue;
								const float ts = depth_min + interval * s;
								const float delta = (ts - t_peak) * rsigma;
								if (delta <= -MEDIAN_GAUSS_CUTOFF) continue;
								if (delta >= MEDIAN_GAUSS_CUTOFF) { T_p[s] *= oma; continue; }
								const float g = FAST_EXP ? __expf(-0.5f * delta * delta) : expf(-0.5f * delta * delta);
								const float omg = 1.0f - alpha * g;
								T_p[s] *= (ts > t_peak ? oma : omg) * rsqrtf(omg);
							}
						}
					}
				}
			}

			int start_id = 0;
			T_lo = T_p[0];
			T_hi = T_p[1];
			#pragma unroll
			for (int p = 1; p < LAST_SPLIT; p++)
			{
				const bool take = (T_p[p] >= 0.5f);
				T_lo = take ? T_p[p] : T_lo;
				T_hi = take ? T_p[p + 1] : T_hi;
				start_id = take ? p : start_id;
			}
			depth_min = depth_min + (float)start_id * interval;
			depth_max = depth_min + interval;
		}

		const float denom = T_lo - T_hi;
		const float w_max = (denom > 0.0f) ? __saturatef((T_lo - 0.5f) / denom) : 0.0f;
		t_med = in_range ? (w_max * depth_max + (1.0f - w_max) * depth_min) : 0.0f;

		// Walk 3 (final): Analytic slope dT/dt using Warp 1-bit bitmap
		{
			int m_toDo = (int)max_contributor;
			for (int i = 0; i < m_rounds; i++, m_toDo -= BLOCK_SIZE)
			{
				const uint32_t g_base = (uint32_t)(i * BLOCK_SIZE);
				if (m_rounds > 1)
				{
					const bool done_round = (!in_range) || (g_base >= last_contributor);
					if (__syncthreads_count(done_round) == BLOCK_SIZE) break;
					const int progress = (int)g_base + tid;
					if (progress < (int)max_contributor)
					{
						const int coll_id = point_list[range.x + progress];
						collected_xy[tid] = points_xy_image[coll_id];
						collected_conic_opacity[tid] = conic_opacity[coll_id];
						collected_ray_planes[tid] = ray_planes[coll_id];
					}
					block.sync();
				}
				const int limit = min(BLOCK_SIZE, m_toDo);
				if (g_base < (uint32_t)BITMAP_MAX_GAUSSIANS)
				{
					if (in_range && g_base < last_contributor)
					{
						const int n_words = (limit + 31) >> 5;
						for (int w = 0; w < n_words; w++)
						{
							uint32_t mask = s_warp_bitmap[warp_id][i * 8 + w];
							while (mask)
							{
								const int b = __ffs(mask) - 1;
								mask &= mask - 1;
								const int j = (w << 5) | b;
								if (g_base + (uint32_t)j >= last_contributor) break;
								const float2 xy = collected_xy[j];
								const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
								const float4 con_o = collected_conic_opacity[j];
								const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
								if (power > 0.0f || power < -5.542f) continue;
								const float4 rp = collected_ray_planes[j];
								const float rsigma = rp.w;
								if (rsigma <= 0.0f) continue;
								const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
								const float t_delta = (t_med - t_peak) * rsigma;
								const float abs_delta = fabsf(t_delta);
								if (abs_delta >= MEDIAN_SLOPE_CUTOFF) continue;
								const float exp_p = FAST_EXP ? __expf(power) : exp(power);
								const float alpha = min(0.99f, con_o.w * exp_p);
								if (alpha < 1.0f / 255.0f) continue;
								const float Gt = alpha * (FAST_EXP ? __expf(-0.5f * t_delta * t_delta) : expf(-0.5f * t_delta * t_delta));
								dTdt += -0.25f * Gt / (1.0f - Gt) * abs_delta * rsigma;
							}
						}
					}
				}
				else
				{
					for (int j = 0; in_range && j < limit; j++)
					{
						if (g_base + (uint32_t)j >= last_contributor) break;
						const float2 xy = collected_xy[j];
						const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
						const float4 con_o = collected_conic_opacity[j];
						const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
						if (power > 0.0f || power < -5.542f) continue;
						const float4 rp = collected_ray_planes[j];
						const float rsigma = rp.w;
						if (rsigma <= 0.0f) continue;
						const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
						const float t_delta = (t_med - t_peak) * rsigma;
						const float abs_delta = fabsf(t_delta);
						if (abs_delta >= MEDIAN_SLOPE_CUTOFF) continue;
						const float exp_p = FAST_EXP ? __expf(power) : exp(power);
						const float alpha = min(0.99f, con_o.w * exp_p);
						if (alpha < 1.0f / 255.0f) continue;
						const float Gt = alpha * (FAST_EXP ? __expf(-0.5f * t_delta * t_delta) : expf(-0.5f * t_delta * t_delta));
						dTdt += -0.25f * Gt / (1.0f - Gt) * abs_delta * rsigma;
					}
				}
			}
		}

		median_ok = in_range && (t_med > 0.0f) && (-dTdt > MEDIAN_MIN_SLOPE);
		if (!median_ok) { t_med = 0.0f; dTdt = 0.0f; }
	}

	if (inside)
	{
		out_median_depth[pix_id] = median_ok ? (t_med * dir_z_cam) : 0.0f;
		out_median_valid[pix_id] = median_ok ? 1.0f : 0.0f;
		median_t_buf[pix_id] = t_med;
		median_dTdt_buf[pix_id] = dTdt;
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
	const float3* ray_plane_normals,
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
	const bool return_median_depth,
	const bool use_analytic_normal,
	const bool geo_only,
	const uint32_t* sorted_tile_ids)
{
	const dim3 launch_grid = (sorted_tile_ids != nullptr) ? dim3(grid.x * grid.y, 1, 1) : grid;

#define RENDER_CUDA_CALL(MEDIAN_FLAG, ANALYTIC_FLAG, GEO_FLAG)                                      \
	renderCUDA<NUM_CHANNELS, NUM_OBJECTS, MEDIAN_FLAG, ANALYTIC_FLAG, GEO_FLAG> << <launch_grid, block >> > ( \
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
		ray_plane_normals,                                                 \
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
		inside,                                                            \
		sorted_tile_ids)

	if (geo_only)
	{
		if (return_median_depth)
		{
			if (use_analytic_normal)
				RENDER_CUDA_CALL(true, true, true);
			else
				RENDER_CUDA_CALL(true, false, true);
		}
		else
		{
			if (use_analytic_normal)
				RENDER_CUDA_CALL(false, true, true);
			else
				RENDER_CUDA_CALL(false, false, true);
		}
	}
	else if (return_median_depth)
	{
		if (use_analytic_normal)
			RENDER_CUDA_CALL(true, true, false);
		else
			RENDER_CUDA_CALL(true, false, false);
	}
	else
	{
		if (use_analytic_normal)
			RENDER_CUDA_CALL(false, true, false);
		else
			RENDER_CUDA_CALL(false, false, false);
	}

#undef RENDER_CUDA_CALL

	if (return_median_depth)
	{
		const int median_iters = getMedianSplitIters();
		const int solver_mode = getMedianSolverMode();
		const int compact_flag = getMedianCompactFlag();
		const bool fast_exp = (getFastExpFlagFwd() != 0);
#define MEDIAN_ARGS \
			ranges, point_list, W, H, means2D, dirs, conic_opacity, ray_planes, \
			focal_x, focal_y, final_T, n_contrib, max_contrib, \
			out_median_depth, out_median_valid, median_t, median_dTdt, \
			sorted_tile_ids, median_iters
		if (solver_mode == 4)
		{
			if (fast_exp) medianDepthFastWalkCUDA<true, 8> << <launch_grid, block >> > (MEDIAN_ARGS);
			else          medianDepthFastWalkCUDA<false, 8> << <launch_grid, block >> > (MEDIAN_ARGS);
		}
		else if (solver_mode == 3)
		{
			if (fast_exp) medianDepthFastWalkCUDA<true, 16> << <launch_grid, block >> > (MEDIAN_ARGS);
			else          medianDepthFastWalkCUDA<false, 16> << <launch_grid, block >> > (MEDIAN_ARGS);
		}
		else if (solver_mode == 2)
		{
			if (fast_exp) medianDepthCachedSolverCUDA<true, true> << <launch_grid, block >> > (MEDIAN_ARGS);
			else          medianDepthCachedSolverCUDA<false, true> << <launch_grid, block >> > (MEDIAN_ARGS);
		}
		else if (solver_mode == 1)
		{
			if (fast_exp) medianDepthCachedSolverCUDA<true, false> << <launch_grid, block >> > (MEDIAN_ARGS);
			else          medianDepthCachedSolverCUDA<false, false> << <launch_grid, block >> > (MEDIAN_ARGS);
		}
		else if (compact_flag)
		{
			if (fast_exp) medianDepthCompactCUDA<true> << <launch_grid, block >> > (MEDIAN_ARGS);
			else          medianDepthCompactCUDA<false> << <launch_grid, block >> > (MEDIAN_ARGS);
		}
		else
		{
			if (fast_exp) medianDepthCUDA<true> << <launch_grid, block >> > (MEDIAN_ARGS);
			else          medianDepthCUDA<false> << <launch_grid, block >> > (MEDIAN_ARGS);
		}
#undef MEDIAN_ARGS
	}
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
	float3* ray_plane_normals,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered,
	const float* sh_dc,
	const float* sh_rest,
	int M_rest,
	bool geo_only)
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
		ray_plane_normals,
		grid,
		tiles_touched,
		prefiltered,
		sh_dc,
		sh_rest,
		M_rest,
		geo_only
		);
}