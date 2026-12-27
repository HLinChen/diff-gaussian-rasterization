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
#include "rasterizer.h"
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace TRANSMITTANCE
{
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
		bool prefiltered, cudaStream_t stream);

	void preprocessPoints(
		int PN, const float* points3D, const float* viewmatrix, const float* projmatrix,
		int W, int H, float2* points2D, float* point_ts, dim3 grid,
		uint32_t* keys, uint32_t* ids, bool prefiltered, cudaStream_t stream);

	void pointRanges(int PN, uint32_t num_tiles, const uint32_t* keys,
		uint2* ranges, cudaStream_t stream);

	void countPointBatches(int B, const uint2* ranges, uint32_t* tile_rounds, cudaStream_t stream);

	void setBlockId(
		int B,
		const uint32_t* tile_offsets,
		const uint32_t* tile_rounds,
		uint32_t* tile_ids, cudaStream_t stream);

	void evaluate(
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
		float early_exit_t, SignUpdate signs, cudaStream_t stream);

}

#endif
