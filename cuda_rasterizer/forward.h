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

#ifndef CUDA_RASTERIZER_FORWARD_H_INCLUDED
#define CUDA_RASTERIZER_FORWARD_H_INCLUDED

#include <cstdint>
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace FORWARD
{
	// Perform initial steps for each Gaussian prior to rasterization.
	void preprocess(int P, int D, int M,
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
		const float focal_x, float focal_y,
		const float tan_fovx, float tan_fovy,
		const float kernel_size,
		int* radii,
		float2* points_xy_image,
		float3* points_xyz_view,
		float* depths,
		float* cov3Ds,
		float* colors,
		float4* conic_opacity,
		float* coefs,
		float4* ray_planes,
		// GGGS analytic ray-plane normal, nullptr == not requested.
		float3* ray_plane_normals,
		const dim3 grid,
		uint32_t* tiles_touched,
		bool prefiltered,
		const float* sh_dc = nullptr,
		const float* sh_rest = nullptr,
		int M_rest = 0,
		bool geo_only = false);

	// Main rasterization method.
	void render(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		const float2* points_xy_image,
		const float3* points_xyz_view,
		const float* features,
		const float* depths,
		const float* normals,
		const float* obj_features,
		const float* dirs,
		const float4* conic_opacity,
		const float4* ray_planes,
		// GGGS analytic ray-plane normals; non-null <=> use_analytic_normal.
		const float3* ray_plane_normals,
		float* final_T,
		uint32_t* n_contrib,
		uint32_t* max_contrib,
		const float* bg_color,
		float* out_color,
		float* median_t,
		const bool* inside,
		const bool return_median_depth,
		const bool use_analytic_normal,
		const bool geo_only = false,
		const uint32_t* sorted_tile_ids = nullptr,
		uint32_t* warp_hit_bmp = nullptr);

	bool useFastMedianSolver();

	void medianDepth(
		const dim3 grid, dim3 block,
		const uint2* ranges, const uint32_t* point_list,
		int W, int H, const float2* means2D, const float* dirs,
		const float4* conic_opacity, const float4* ray_planes,
		float focal_x, float focal_y, const float* final_T,
		const uint32_t* n_contrib, const uint32_t* max_contrib,
		float* out_median_depth, float* out_median_valid,
		float* median_t, float* median_dTdt,
		const uint32_t* sorted_tile_ids, bool geo_only,
		const uint32_t* warp_hit_bmp, uint32_t* warp_med_bwd_bmp);

	void count_gaussian(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		const float2* points_xy_image,
		const float* features,
		const float4* conic_opacity,
		float* final_T,
		uint32_t* n_contrib,
		const float* bg_color,
		int* gaussians_count,
		float* important_score,
		float* out_color);

	void visi_gaussian(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		const float2* points_xy_image,
		const float* features,
		const float4* conic_opacity,
		float* final_T,
		uint32_t* n_contrib,
		const float* bg_color,
		int* gaussians_count,
		float* important_score,
		float* out_color);
	
	void visi_gaussian_acc(
		const dim3 grid, dim3 block,
		const uint2* ranges,
		const uint32_t* point_list,
		int W, int H,
		const float2* points_xy_image,
		const float4* conic_opacity,
		int* gaussians_count);
}


#endif