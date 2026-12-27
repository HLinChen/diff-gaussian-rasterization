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

#ifndef CUDA_RASTERIZER_BACKWARD_H_INCLUDED
#define CUDA_RASTERIZER_BACKWARD_H_INCLUDED

#include <cstdint>
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace BACKWARD
{
	void render(
		const dim3 grid, dim3 block,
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
		// --- GGGS continuous median depth ---------------------------------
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
		// --- GGGS analytic ray-plane normal -------------------------------
		const float3* ray_plane_normals,
		float3* dL_dray_plane_normals,
		const bool use_analytic_normal,
		const uint32_t* sorted_tile_ids = nullptr,
		const uint32_t* warp_hit_bmp = nullptr,
		const uint32_t* warp_med_bwd_bmp = nullptr);

	void preprocess(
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
		// --- GGGS continuous median depth / Mip-Splatting ------------------
		const float4* conic_opacity,
		const float* coefs,
		const float kernel_size,
		const float4* dL_dray_planes,
		const bool return_median_depth,
		// --- GGGS analytic ray-plane normal -------------------------------
		const float3* dL_dray_plane_normals,
		const bool use_analytic_normal,
		// --- Split SH (zero-copy features_dc + features_rest) -------------
		const float* sh_dc = nullptr,
		const float* sh_rest = nullptr,
		int M_rest = 0,
		float* dL_dsh_dc = nullptr,
		float* dL_dsh_rest = nullptr);
}

#endif