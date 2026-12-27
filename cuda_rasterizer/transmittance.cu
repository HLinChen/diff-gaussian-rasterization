/*
 * Forward-only transmittance query, see transmittance.h for the invariants.
 *
 * The point-side binning follows GOF/GGGS (adopted by GGGS's sample_forward.cu
 * and rasterizer_impl.cu), but the Gaussian-side geometry is produced by a
 * dedicated preprocess that reuses our cov_utils.h / ray_plane.h helpers, i.e.
 * the exact same arithmetic as the differentiable render path.
 */

#include "transmittance.h"
#include "auxiliary.h"
#include "config.h"
#include "cov_utils.h"
#include "ray_plane.h"
#include <cooperative_groups.h>

namespace cg = cooperative_groups;
using TRANSMITTANCE::SignUpdate;

// ---------------------------------------------------------------------------
// Gaussian-side preprocess
// ---------------------------------------------------------------------------
__global__ void transmittancePreprocessGaussiansCUDA(
	int P,
	const float* orig_points,
	const glm::vec3* scales,
	const float scale_modifier,
	const glm::vec4* rotations,
	const float* opacities,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const int W, int H,
	const float focal_x, float focal_y,
	const float tan_fovx, float tan_fovy,
	int* radii,
	float2* points_xy_image,
	float* depths,
	float* cov3Ds,
	float4* conic_opacity,
	float4* ray_planes,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	radii[idx] = 0;
	tiles_touched[idx] = 0;

	float3 p_view;
	if (!in_frustum(idx, orig_points, viewmatrix, projmatrix, prefiltered, p_view))
		return;

	const float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	const float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	const float p_w = 1.0f / (p_hom.w + 0.0000001f);
	const float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };

	// Undilated 3D covariance: either precomputed or from the scale/rot pair.
	// Defensive: if neither representation was supplied, do not touch `scales`.
	const float* cov3D;
	if (cov3D_precomp == nullptr && (scales == nullptr || rotations == nullptr))
		return;
	if (cov3D_precomp != nullptr)
	{
		cov3D = cov3D_precomp + idx * 6;
	}
	else
	{
		computeCov3D(scales[idx], scale_modifier, rotations[idx], cov3Ds + idx * 6);
		cov3D = cov3Ds + idx * 6;
	}

	// INVARIANT #2: kernel_size is HARDCODED to 0.0f on this path.  This keeps
	// coef == 1.0f (conic_opacity.w == opacities[idx]) and therefore keeps the
	// 2D alpha consistent with ray_plane.rsigma from the undilated covariance.
	float coef = 1.0f;
	const float3 cov = computeCov2D(
		p_orig, focal_x, focal_y, tan_fovx, tan_fovy,
		0.0f, cov3D, viewmatrix, coef);

	const float det = (cov.x * cov.z - cov.y * cov.y);
	if (det == 0.0f)
		return;
	const float det_inv = 1.f / det;
	const float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };

	const float op_eff = opacities[idx] * coef;
	if (op_eff < 1.0f / 255.0f)
		return;
	const float mid = 0.5f * (cov.x + cov.z);
	const float lambda1 = mid + sqrtf(fmaxf(0.1f, mid * mid - det));
	const float lambda2 = mid - sqrtf(fmaxf(0.1f, mid * mid - det));
	const float extent = sqrtf(fmaxf(lambda1, lambda2));
	const float radius = ceilf(3.f * extent);
	const float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };
	if (!(radius > 0.f && radius < 0x1p31f && isfinite(point_image.x) && isfinite(point_image.y)))
		return;
	const int outer_radius = (int)radius;
	uint2 rect_min, rect_max;
	getRect(point_image, outer_radius, rect_min, rect_max, grid);
	if (rect_min.x >= rect_max.x || rect_min.y >= rect_max.y)
		return;

	// INVARIANT #4: the SAME computeRayPlane as forward.cu / backward.cu.
	computeRayPlane(
		p_orig, focal_x, focal_y, tan_fovx, tan_fovy,
		cov3D, viewmatrix,
		(scales != nullptr && rotations != nullptr) ? (const glm::vec3*)(scales + idx) : nullptr,
		(scales != nullptr && rotations != nullptr) ? (const glm::vec4*)(rotations + idx) : nullptr,
		scale_modifier,
		ray_planes[idx]);

	// Sort key is camera-z (exactly as the trained render path's forward.cu);
	// it only affects the front-to-back early-out, not the transmittance value.
	depths[idx] = p_view.z;
	points_xy_image[idx] = point_image;
	radii[idx] = outer_radius;
	conic_opacity[idx] = { conic.x, conic.y, conic.z, op_eff };
	// The count pass verifies this candidate radius against the full 3-sigma
	// box before replacing the scratch value with the actual tile count.
	const float sigma_mult = sqrtf(fmaxf(0.0f, 2.0f * logf(255.0f * op_eff)));
	tiles_touched[idx] = max(1, (int)ceilf(fminf(radius, sigma_mult * extent)));
}

// ---------------------------------------------------------------------------
// Point-side preprocess
// ---------------------------------------------------------------------------
__global__ void transmittancePreprocessPointsCUDA(
	int PN,
	const float* points3D,
	const float* viewmatrix,
	const float* projmatrix,
	const int W, int H,
	float2* points2D,
	float* point_ts,
	const dim3 grid,
	uint32_t* keys, uint32_t* ids,
	bool prefiltered)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= PN)
		return;

	keys[idx] = grid.x * grid.y; // sentinel sorts after all real tiles
	ids[idx] = idx;

	float3 p_view;
	if (!in_frustum(idx, points3D, viewmatrix, projmatrix, prefiltered, p_view))
		return;
	if (!(p_view.z > NEAR_PLANE && isfinite(p_view.z)))
		return;

	const float3 p_orig = { points3D[3 * idx], points3D[3 * idx + 1], points3D[3 * idx + 2] };
	const float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	const float p_w = 1.0f / (p_hom.w + 0.0000001f);
	const float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };
	const float2 point_image = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };

	if (!(point_image.x >= 0.0f && point_image.x <= (float)(W - 1) &&
		  point_image.y >= 0.0f && point_image.y <= (float)(H - 1)))
		return;

	// INVARIANT #1: EUCLIDEAN ray parameter, matching ray_plane.z == tc.
	point_ts[idx] = norm3df(p_view.x, p_view.y, p_view.z);
	points2D[idx] = point_image;
	const int x = min((int)grid.x - 1, (int)((point_image.x + 0.5f) / BLOCK_X));
	const int y = min((int)grid.y - 1, (int)((point_image.y + 0.5f) / BLOCK_Y));
	keys[idx] = y * grid.x + x;
}

__global__ void pointRangesCUDA(int PN, uint32_t num_tiles, const uint32_t* keys, uint2* ranges)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= PN) return;
	const uint32_t tile = keys[i];
	if (tile >= num_tiles) return;
	if (i == 0 || keys[i - 1] != tile) ranges[tile].x = i;
	if (i == PN - 1 || keys[i + 1] != tile) ranges[tile].y = i + 1;
}

__global__ void transmittanceCountPointBatchesCUDA(int B, const uint2* ranges, uint32_t* tile_rounds)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= B)
		return;
	constexpr int POINTS_PER_BLOCK = BLOCK_SIZE * TRANSMITTANCE_SAMPLE_BATCH_SIZE;
	const uint2 range = ranges[idx];
	tile_rounds[idx] = (range.y - range.x + POINTS_PER_BLOCK - 1) / POINTS_PER_BLOCK;
}

__global__ void transmittanceSetBlockIdCUDA(
	int B,
	const uint32_t* tile_offsets,
	const uint32_t* tile_rounds,
	uint32_t* tile_ids)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= B)
		return;
	uint32_t off = (idx == 0) ? 0 : tile_offsets[idx - 1];
	const int rounds = tile_rounds[idx];
	for (int i = 0; i < rounds; i++)
		tile_ids[off++] = idx;
}

// ---------------------------------------------------------------------------
// T(x) query
// ---------------------------------------------------------------------------
template <int SAMPLES_PRE_ROUND>
__global__ void __launch_bounds__(BLOCK_SIZE)
transmittanceEvaluateCUDA(
	const uint32_t* __restrict__ d_num_blocks,
	const uint32_t* __restrict__ tile_ids,
	const uint32_t* __restrict__ tile_offsets,
	const uint2* __restrict__ gaussian_ranges,
	const uint2* __restrict__ point_ranges,
	const uint32_t* __restrict__ gaussian_list,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const float2* __restrict__ points2D,
	const float* __restrict__ point_ts,
	const float2* __restrict__ gaussians2D,
	const float4* __restrict__ conic_opacity,
	const float4* __restrict__ ray_planes,
	float* __restrict__ out_transmittance,
	bool* __restrict__ inside,
	const float early_exit_t,
	SignUpdate signs)
{
	if (blockIdx.x >= *d_num_blocks) return;
	auto block = cg::this_thread_block();
	const uint32_t block_id = block.group_index().x;
	const int tile_id = tile_ids[block_id];
	const uint32_t tile_offset = (tile_id == 0) ? 0 : tile_offsets[tile_id - 1];
	const int p_round = block_id - tile_offset;
	const uint2 p_range = point_ranges[tile_id];

	const uint2 range = gaussian_ranges[tile_id];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

	__shared__ float2 collected_xy[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];
	__shared__ float4 collected_ray_planes[BLOCK_SIZE];

	bool done[SAMPLES_PRE_ROUND] = { false };
	float T_point[SAMPLES_PRE_ROUND];
	float T_gaussian[SAMPLES_PRE_ROUND];
	uint32_t point_idx[SAMPLES_PRE_ROUND];
	float2 point_xy[SAMPLES_PRE_ROUND];
	float point_t[SAMPLES_PRE_ROUND];
	int point_done = 0;
	int point_num_round = 0;
	#pragma unroll
	for (int p = 0; p < SAMPLES_PRE_ROUND; p++)
	{
		const int progress = (p_round * SAMPLES_PRE_ROUND + p) * BLOCK_SIZE + block.thread_rank();
		if (p_range.x + progress < p_range.y)
		{
			T_point[p] = 1.f;
			T_gaussian[p] = 1.f;
			const int pid = point_list[p_range.x + progress];
			point_idx[p] = pid;
			point_xy[p] = points2D[pid];
			point_t[p] = point_ts[pid];
			point_num_round++;
		}
		else
		{
			done[p] = true;
		}
	}
	bool all_done = point_num_round == 0;
	int toDo = range.y - range.x;
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		const int block_done = __syncthreads_and(all_done);
		if (block_done)
			break;

		const int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			const int coll_id = gaussian_list[range.x + progress];
			collected_xy[block.thread_rank()] = gaussians2D[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
			collected_ray_planes[block.thread_rank()] = ray_planes[coll_id];
		}
		block.sync();

		for (int j = 0; !all_done && j < min(BLOCK_SIZE, toDo); j++)
		{
			const float2 xy = collected_xy[j];
			const float4 con_o = collected_conic_opacity[j];
			const float4 rp = collected_ray_planes[j];
			#pragma unroll
			for (int p = 0; p < SAMPLES_PRE_ROUND; p++)
			{
				if (done[p])
					continue;
				const float2 d = { xy.x - point_xy[p].x, xy.y - point_xy[p].y };
				const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
				if (power > 0.0f || power < -5.542f)
					continue;

				const float alpha = fminf(0.99f, con_o.w * expf(power));
				if (alpha < 1.0f / 255.0f)
					continue;
				const float test_T = T_gaussian[p] * (1.f - alpha);
				if (test_T < 0.0001f)
				{
					done[p] = true;
					point_done++;
					continue;
				}

				const float t_peak = rp.x * d.x + rp.y * d.y + rp.z;
				const float rsigma = rp.w;
				// INVARIANTS #1 + #4: point_t is ||p_cam|| and this is the very
				// same factor the median-depth render uses to solve T(t)=0.5.
				// Exact FP32 +-6sigma cutoff avoids expf/rsqrtf on ~85% of pairs.
				if (rsigma <= 0.0f)
				{
					if (point_t[p] > t_peak)
						T_point[p] *= (1.0f - alpha);
				}
				else
				{
					const float delta = (point_t[p] - t_peak) * rsigma;
					if (delta <= -MEDIAN_GAUSS_CUTOFF)
					{
						// factor == 1.0f
					}
					else if (delta >= MEDIAN_GAUSS_CUTOFF)
					{
						T_point[p] *= (1.0f - alpha);
					}
					else
					{
						T_point[p] *= stochasticSolidFactor(point_t[p], t_peak, rsigma, alpha);
					}
				}
				T_gaussian[p] = test_T;
				if (early_exit_t > 0.0f && T_point[p] < early_exit_t)
				{
					done[p] = true;
					point_done++;
				}
			}
			all_done = point_done == point_num_round;
		}
	}

	#pragma unroll
	for (int p = 0; p < SAMPLES_PRE_ROUND; p++)
	{
		if (p < point_num_round)
		{
			// Every factor is <= 1 analytically; the clamp only absorbs float
			// rounding in a long product and guarantees T in [0, 1].
			const float T = fminf(1.f, fmaxf(0.f, T_point[p]));
			const uint32_t pid = point_idx[p];
			if (signs.state)
			{
				// Active indices are unique. Invalid points never reach this loop.
				const int64_t dst = signs.idx64 ? signs.idx64[pid] :
					(signs.idx32 ? (int64_t)signs.idx32[pid] : (int64_t)pid);
				if (dst < 0 || dst >= signs.size) continue;
				const uint8_t value = T > signs.iso ? 3 : (T == signs.iso ? 2 : 1);
				if (value > signs.state[dst]) signs.state[dst] = value;
			}
			else
			{
				out_transmittance[pid] = T;
				inside[pid] = true;
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------
void TRANSMITTANCE::preprocessGaussians(
	int P,
	const float* means3D,
	const glm::vec3* scales,
	const float scale_modifier,
	const glm::vec4* rotations,
	const float* opacities,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const int W, int H,
	const float focal_x, float focal_y,
	const float tan_fovx, float tan_fovy,
	int* radii,
	float2* means2D,
	float* depths,
	float* cov3Ds,
	float4* conic_opacity,
	float4* ray_planes,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered, cudaStream_t stream)
{
	transmittancePreprocessGaussiansCUDA << <1 + (P - 1) / 256, 256, 0, stream >> > (
		P, means3D, scales, scale_modifier, rotations, opacities,
		cov3D_precomp, viewmatrix, projmatrix,
		W, H, focal_x, focal_y, tan_fovx, tan_fovy,
		radii, means2D, depths, cov3Ds,
		conic_opacity, ray_planes, grid, tiles_touched, prefiltered);
}

void TRANSMITTANCE::preprocessPoints(
	int PN, const float* points3D, const float* viewmatrix, const float* projmatrix,
	int W, int H, float2* points2D, float* point_ts, dim3 grid,
	uint32_t* keys, uint32_t* ids, bool prefiltered, cudaStream_t stream)
{
	transmittancePreprocessPointsCUDA<<<1 + (PN - 1) / 256, 256, 0, stream>>>(
		PN, points3D, viewmatrix, projmatrix, W, H, points2D, point_ts, grid, keys, ids, prefiltered);
}

void TRANSMITTANCE::pointRanges(int PN, uint32_t num_tiles, const uint32_t* keys,
	uint2* ranges, cudaStream_t stream)
{
	pointRangesCUDA<<<1 + (PN - 1) / 256, 256, 0, stream>>>(PN, num_tiles, keys, ranges);
}

void TRANSMITTANCE::countPointBatches(int B, const uint2* ranges, uint32_t* tile_rounds, cudaStream_t stream)
{
	transmittanceCountPointBatchesCUDA << <1 + (B - 1) / 256, 256, 0, stream >> > (B, ranges, tile_rounds);
}

void TRANSMITTANCE::setBlockId(
	int B,
	const uint32_t* tile_offsets,
	const uint32_t* tile_rounds,
	uint32_t* tile_ids, cudaStream_t stream)
{
	transmittanceSetBlockIdCUDA << <1 + (B - 1) / 256, 256, 0, stream >> > (B, tile_offsets, tile_rounds, tile_ids);
}

void TRANSMITTANCE::evaluate(
	int capacity, const uint32_t* d_num_blocks,
	const uint32_t* tile_ids,
	const uint32_t* tile_offsets,
	const uint2* gaussian_ranges,
	const uint2* point_ranges,
	const uint32_t* gaussian_list,
	const uint32_t* point_list,
	int W, int H,
	const float2* points2D,
	const float* point_ts,
	const float2* gaussians2D,
	const float4* conic_opacity,
	const float4* ray_planes,
	float* out_transmittance,
	bool* inside,
	float early_exit_t, SignUpdate signs, cudaStream_t stream)
{
	transmittanceEvaluateCUDA<TRANSMITTANCE_SAMPLE_BATCH_SIZE> <<<capacity, BLOCK_SIZE, 0, stream>>>(
		d_num_blocks,
		tile_ids, tile_offsets, gaussian_ranges, point_ranges,
		gaussian_list, point_list,
		W, H, points2D, point_ts, gaussians2D, conic_opacity, ray_planes,
		out_transmittance, inside, early_exit_t, signs);
}
