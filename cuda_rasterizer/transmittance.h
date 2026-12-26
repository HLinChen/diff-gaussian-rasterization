/*
 * Forward-only point-query API for the GGGS (Stochastic Solids) level set.
 *
 * This is the CUDA side of Marching Tetrahedra extraction: given a set of
 * world-space query points and one camera, evaluate
 *
 *     T(x) = prod_i f_i(||x_cam||)     (see ray_plane.h)
 *
 * where f_i is the stochastic-solid transmittance factor of Gaussian i at the
 * projection of x.  Extraction happens entirely under @torch.no_grad(), so
 * there is deliberately NO backward kernel here.
 *
 * Design invariants (see the Wave 2 audit in the plan document):
 *   1. The point ray parameter is EUCLIDEAN ||p_cam||, never p_cam.z, because
 *      ray_plane.z == tc == ||mean_cam||.
 *   2. kernel_size is hardcoded 0.0f: ray_plane.rsigma comes from the
 *      UNDILATED 3D covariance, while conic_opacity.w would be the 2D-dilated
 *      alpha.  There is intentionally no kernel_size parameter anywhere in
 *      this API.
 *   3. This module has its OWN Gaussian preprocess, which writes only the
 *      buffers it owns.  FORWARD::preprocess is never called with nullptr
 *      colors_precomp / points_xyz_view / coefs, so there is no null-deref
 *      risk on the query path.
 *   4. computeRayPlane and stochasticSolidFactor are reused verbatim from
 *      ray_plane.h, so T(unproject(median_depth)) == 0.5 to < 1e-3.
 */

#ifndef CUDA_RASTERIZER_TRANSMITTANCE_H_INCLUDED
#define CUDA_RASTERIZER_TRANSMITTANCE_H_INCLUDED

#include <cstdint>
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace TRANSMITTANCE
{
	// Dedicated Gaussian-side preprocess for the transmittance query.  Produces
	// the same means2D / conic_opacity / ray_planes / radii / depths / tile
	// counts as FORWARD::preprocess with kernel_size == 0.0f, but computes no
	// SH colours, no 3D view positions and no coefs.
	void preprocessGaussians(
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
		bool prefiltered);

	// Point-side preprocess.  `point_ts` receives ||p_cam|| (INVARIANT #1) and
	// `tiles_touched` is 0 or 1 (each point belongs to exactly one tile).
	void preprocessPoints(
		int PN,
		const float* points3D,
		const float* viewmatrix,
		const float* projmatrix,
		const int W, int H,
		const float focal_x, float focal_y,
		const float tan_fovx, float tan_fovy,
		float2* points2D,
		float* point_ts,
		const dim3 grid,
		uint32_t* tiles_touched,
		bool prefiltered);

	// One [ tile | 0 ] key / point index pair per visible point.  The lower 32
	// bits are zero: points are sorted by tile only (order within a tile is
	// irrelevant because every point carries its own transmittance product).
	void createWithKeys(
		int PN,
		const float2* points2D,
		const uint32_t* offsets,
		const uint32_t* tiles_touched,
		uint64_t* keys_unsorted,
		uint32_t* values_unsorted,
		const dim3 grid);

	// Number of duplicated-tile blocks needed to cover each tile's points:
	// ceil(num_points_in_tile / (BLOCK_SIZE * TRANSMITTANCE_SAMPLE_BATCH_SIZE)).
	void countPointBatches(
		int B,
		const uint2* ranges,
		uint32_t* tile_rounds);

	// Expand the prefix sum of tile_rounds into one tile id per block.
	void setBlockId(
		int B,
		const uint32_t* tile_offsets,
		const uint32_t* tile_rounds,
		uint32_t* tile_ids);

	// T(point) for every point inside the frustum; `inside[pid] = true` marks
	// the entries that were written.  Points outside stay at their initial 0.0.
	void evaluate(
		const int num_duplicated_tiles,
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
		const float early_exit_t = 0.0f);
}

#endif
