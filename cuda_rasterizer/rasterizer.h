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

#ifndef CUDA_RASTERIZER_H_INCLUDED
#define CUDA_RASTERIZER_H_INCLUDED

#include <cstdint>
#include <cuda_runtime_api.h>
#include <vector>
#include <functional>

namespace TRANSMITTANCE
{
	// Optional scatter into a global state array. Without an index tensor
	// query point i owns state[i].
	struct SignUpdate
	{
		uint8_t* state = nullptr;
		const int32_t* idx32 = nullptr;
		const int64_t* idx64 = nullptr;
		int64_t size = 0;
		float iso = 0.5f;
	};
}

namespace CudaRasterizer
{
	class Rasterizer
	{
	public:

		static void markVisible(
			int P,
			float* means3D,
			float* viewmatrix,
			float* projmatrix,
			bool* present);

		static int forward(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> imageBuffer,
			const int P, int D, int M,
			const float* background,
			const int width, int height,
			const float* means3D,
			const float* shs,
			const float* colors_precomp,
			const float* normals_precomp,
			const float* sh_objs,
			const float* opacities,
			const float* scales,
			const float scale_modifier,
			const float* rotations,
			const float* cov3D_precomp,
			const float* viewmatrix,
			const float* projmatrix,
			const float* dirs,
			const float* cam_pos,
			const float tan_fovx, float tan_fovy,
			const float kernel_size,
			const bool prefiltered,
			float* out_color,
			float* out_median_depth,
			float* out_median_valid,
			int* radii = nullptr,
			const bool* inside = nullptr,
			const bool return_median_depth = false,
			// GGGS analytic ray-plane normal: when true the per-Gaussian normal
			// blended into out_color[NORMAL_OFFSET..] is derived from the ray
			// plane instead of being taken from `normals_precomp`.
			const bool use_analytic_normal = false,
			bool debug = false,
			const float* sh_dc = nullptr,
			const float* sh_rest = nullptr,
			int M_rest = 0,
			const bool geo_only = false);

		// overload forward 
		static int forwardCount(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> imageBuffer,
			const int P, int D, int M,
			const float* background,
			const int width, int height,
			const float* means3D,
			const float* shs,
			const float* colors_precomp,
			const float* opacities,
			const float* scales,
			const float scale_modifier,
			const float* rotations,
			const float* cov3D_precomp,
			const float* viewmatrix,
			const float* projmatrix,
			const float* cam_pos,
			const float tan_fovx, float tan_fovy,
			const bool prefiltered,
			float* out_color,
			int* gaussians_count,
			float* important_score,
			int* radii = nullptr,
			bool debug = false);

		// overload forward 
		static int forwardVisi(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> imageBuffer,
			const int P, int D, int M,
			const float* background,
			const int width, int height,
			const float* means3D,
			const float* shs,
			const float* colors_precomp,
			const float* opacities,
			const float* scales,
			const float scale_modifier,
			const float* rotations,
			const float* cov3D_precomp,
			const float* viewmatrix,
			const float* projmatrix,
			const float* cam_pos,
			const float tan_fovx, float tan_fovy,
			const bool prefiltered,
			float* out_color,
			int* gaussians_count,
			float* important_score,
			int* radii = nullptr,
			bool debug = false);

		// overload forward 
		static int forwardVisiAcc(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> imageBuffer,
			const int P, int D, int M,
			const int width, int height,
			const float* means3D,
			const float* shs,
			const float* colors_precomp,
			const float* opacities,
			const float* scales,
			const float scale_modifier,
			const float* rotations,
			const float* cov3D_precomp,
			const float* viewmatrix,
			const float* projmatrix,
			const float* cam_pos,
			const float tan_fovx, float tan_fovy,
			const bool prefiltered,
			int* gaussians_count,
			int* radii = nullptr,
			bool debug = false);

		// Forward-only Marching-Tetrahedra transmittance point query.  There is
		// NO kernel_size argument: the query path hardcodes 0.0f so that the
		// conic alpha stays consistent with ray_plane.rsigma.
		static int evaluateTransmittance(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> pointBuffer,
			std::function<char* (size_t)> pointBinningBuffer,
			std::function<char* (size_t)> tileBuffer,
			std::function<char* (size_t)> duplicatedTileBuffer,
			const int PN, const int P,
			const int width, int height,
			const float* points3D,
			const float* means3D,
			const float* opacities,
			const float* scales,
			const float scale_modifier,
			const float* rotations,
			const float* cov3D_precomp,
			const float* viewmatrix,
			const float* projmatrix,
			const float* cam_pos,
			const float tan_fovx, float tan_fovy,
			const bool prefiltered,
			float* out_transmittance,
			bool* inside,
			bool debug = false, cudaStream_t stream = nullptr);

		static int prepareTransmittanceView(
			std::function<char* (size_t)> geometryBuffer,
			std::function<char* (size_t)> binningBuffer,
			std::function<char* (size_t)> tileBuffer,
			const int P,
			const int width, int height,
			const float* means3D,
			const float* opacities,
			const float* scales,
			const float scale_modifier,
			const float* rotations,
			const float* cov3D_precomp,
			const float* viewmatrix,
			const float* projmatrix,
			const float tan_fovx, float tan_fovy,
			const bool prefiltered,
			bool debug = false, cudaStream_t stream = nullptr);

		static int compactTransmittanceView(
			char* geometry, char* binning, int P, int num_rendered,
			std::function<char* (size_t)> compactGeometry,
			std::function<char* (size_t)> compactList,
			bool debug, cudaStream_t stream);

		static void queryTransmittanceView(
			char* geom_buffer,
			char* binning_buffer,
			char* tile_buffer,
			std::function<char* (size_t)> pointBuffer,
			std::function<char* (size_t)> pointBinningBuffer,
			std::function<char* (size_t)> duplicatedTileBuffer,
			const int PN, const int P, const int num_rendered,
			const int width, int height,
			const float* points3D,
			const float* viewmatrix,
			const float* projmatrix,
			const float tan_fovx, float tan_fovy,
			const bool prefiltered,
			float* out_transmittance,
			bool* inside,
			const float early_exit_t = 0.0f,
			bool debug = false, cudaStream_t stream = nullptr,
			int compact_count = -1, TRANSMITTANCE::SignUpdate signs = {});

		static void backward(
			const int P, int D, int M, int R,
			const float* background,
			const int width, int height,
			const float* means3D,
			const float* shs,
			const float* colors_precomp,
			const float* normals_precomp,
			const float* sh_objs,
			const float* alpha,
			const float* depth,
			const float* scales,
			const float scale_modifier,
			const float* rotations,
			const float* cov3D_precomp,
			const float* viewmatrix,
			const float* projmatrix,
			const float* dirs,
			const float* campos,
			const float tan_fovx, float tan_fovy,
			const float kernel_size,
			const int* radii,
			char* geom_buffer,
			char* binning_buffer,
			char* image_buffer,
			const float* dL_dpix,
			const float* median_valid,
			const float* dL_dmedian_depth,
			float* dL_dmean2D,
			float* dL_dmean2D_densify,
			float* dL_dconic,
			float* dL_dopacity,
			float* dL_dcolor,
			float* dL_ddepth,
			float* dL_dnormal,
			float* dL_dobjects,
			float* dL_dmean3D,
			float* dL_dxyz_view,
			float* dL_dcov3D,
			float* dL_dsh,
			float* dL_dscale,
			float* dL_drot,
			float* dL_dray_planes,
			// dL/d(analytic ray-plane normal), [P, 3]; nullptr when the
			// analytic normal is disabled.
			float* dL_dray_plane_normals,
			const bool* inside,
			const bool return_median_depth,
			const bool median_depth_opacity_grad,
			const bool median_depth_densify_grad,
			const bool use_analytic_normal,
			bool debug,
			const float* sh_dc = nullptr,
			const float* sh_rest = nullptr,
			int M_rest = 0,
			float* dL_dsh_dc = nullptr,
			float* dL_dsh_rest = nullptr);
	};
};

#endif