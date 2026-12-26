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

#pragma once
#include <torch/extension.h>
#include <cstdio>
#include <tuple>
#include <string>
	
// (rendered, outmap, radii, geomBuffer, binningBuffer, imgBuffer,
//  median_depth, median_valid)
// `median_depth` / `median_valid` are [1, H, W] float32 when
// `return_median_depth` is true and empty (numel == 0) otherwise.
std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
RasterizeGaussiansCUDA(
	const torch::Tensor& background,
	const torch::Tensor& means3D,
    const torch::Tensor& colors,
    const torch::Tensor& normals,
	const torch::Tensor& sh_objs,
    const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const torch::Tensor& dirs,
	const float tan_fovx,
	const float tan_fovy,
    const int image_height,
    const int image_width,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
	const bool prefiltered,
	const torch::Tensor& inside,
	const bool debug,
	const bool return_median_depth,
	const float kernel_size,
	const bool use_analytic_normal,
	const torch::Tensor& sh_dc,
	const torch::Tensor& sh_rest,
	const bool geo_only);

std::tuple<torch::Tensor, torch::Tensor, int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
CountGaussiansCUDA(
	const torch::Tensor& background,
	const torch::Tensor& means3D,
    const torch::Tensor& colors,
    const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx, 
	const float tan_fovy,
    const int image_height,
    const int image_width,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
	const bool prefiltered,
	const bool debug,
	const bool f_count);

std::tuple<torch::Tensor, torch::Tensor, int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
VisiGaussiansCUDA(
	const torch::Tensor& background,
	const torch::Tensor& means3D,
    const torch::Tensor& colors,
    const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx, 
	const float tan_fovy,
    const int image_height,
    const int image_width,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
	const bool prefiltered,
	const bool debug,
	const bool f_count);

std::tuple<torch::Tensor, int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
VisiGaussiansAccCUDA(
	const torch::Tensor& means3D,
    const torch::Tensor& colors,
    const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx, 
	const float tan_fovy,
    const int image_height,
    const int image_width,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
	const bool prefiltered,
	const bool debug,
	const bool f_count);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
 RasterizeGaussiansBackwardCUDA(
 	const torch::Tensor& background,
	const torch::Tensor& means3D,
	const torch::Tensor& radii,
    const torch::Tensor& colors,
    const torch::Tensor& normals,
	const torch::Tensor& sh_objs,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
    const torch::Tensor& projmatrix,
	const torch::Tensor& dirs,
	const float tan_fovx, 
	const float tan_fovy,
    const torch::Tensor& dL_dout_color,
	// const torch::Tensor& dL_dout_depth,
	// // const torch::Tensor& dL_dout_median_depth,
	// const torch::Tensor& dL_dout_normal,
    // const torch::Tensor& dL_dout_objects,
	// const torch::Tensor& dL_dout_alpha,
	const torch::Tensor& sh,
	const int degree,
	const torch::Tensor& campos,
	const torch::Tensor& geomBuffer,
	const int R,
	const torch::Tensor& binningBuffer,
	const torch::Tensor& imageBuffer,
	const torch::Tensor& alpha,
	const torch::Tensor& depth,
	const torch::Tensor& inside,
	const bool debug,
	const torch::Tensor& median_valid,
	const torch::Tensor& dL_dout_median_depth,
	const bool return_median_depth,
	const bool median_depth_opacity_grad,
	const bool median_depth_densify_grad,
	const float kernel_size,
	const bool use_analytic_normal,
	const torch::Tensor& sh_dc,
	const torch::Tensor& sh_rest);

std::tuple<torch::Tensor, torch::Tensor> Compute3DFilterCUDA(
	const torch::Tensor& xyz,
	const torch::Tensor& cam_R,
	const torch::Tensor& cam_t,
	const torch::Tensor& cam_bx,
	const torch::Tensor& cam_by);

std::tuple<torch::Tensor, torch::Tensor> FusedBilateralNCCForwardCUDA(
	const torch::Tensor& gray_ref,
	const torch::Tensor& gray_nei,
	const torch::Tensor& uv_ref,
	const torch::Tensor& offsets,
	const torch::Tensor& K_ref_inv,
	const torch::Tensor& K_nei,
	const torch::Tensor& R_rel,
	const torch::Tensor& t_rel,
	const torch::Tensor& n_cam_ref,
	const torch::Tensor& d_plane,
	const torch::Tensor& w_geo,
	const torch::Tensor& geo_ok,
	const int center_idx,
	const bool bilateral,
	const float sigma_color,
	const float ncc_min_corr,
	const float ncc_min_var,
	const bool ncc_square,
	const float eps);

std::tuple<torch::Tensor, torch::Tensor> FusedBilateralNCCBackwardCUDA(
	const torch::Tensor& gray_ref,
	const torch::Tensor& gray_nei,
	const torch::Tensor& uv_ref,
	const torch::Tensor& offsets,
	const torch::Tensor& K_ref_inv,
	const torch::Tensor& K_nei,
	const torch::Tensor& R_rel,
	const torch::Tensor& t_rel,
	const torch::Tensor& n_cam_ref,
	const torch::Tensor& d_plane,
	const torch::Tensor& w_geo,
	const torch::Tensor& valid_mask,
	const torch::Tensor& dL_dresid,
	const int center_idx,
	const bool bilateral,
	const float sigma_color,
	const bool ncc_square,
	const float eps);

void SparseAdamStepCUDA(
	torch::Tensor& param,
	const torch::Tensor& grad,
	torch::Tensor& exp_avg,
	torch::Tensor& exp_avg_sq,
	const torch::Tensor& visible,
	const int64_t step,
	const float lr,
	const float beta1,
	const float beta2,
	const float eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
FusedSSIMForwardCUDA(
	const torch::Tensor& img1,
	const torch::Tensor& img2,
	const float C1,
	const float C2,
	const bool need_grad);

torch::Tensor FusedSSIMBackwardCUDA(
	const torch::Tensor& img1,
	const torch::Tensor& img2,
	const torch::Tensor& dL_dmap,
	const torch::Tensor& dm_dmu1,
	const torch::Tensor& dm_dm11,
	const torch::Tensor& dm_dm12);

// Forward-only GGGS transmittance point query for Marching Tetrahedra.
// Returns (num_rendered, transmittance [PN] float32, inside [PN] bool).
// NOTE: no kernel_size argument - the CUDA path hardcodes 0.0f.
std::tuple<int, torch::Tensor, torch::Tensor>
evaluateTransmittancefromSingleView(
	const torch::Tensor& points3D,
	const torch::Tensor& means3D,
	const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx,
	const float tan_fovy,
	const int image_height,
	const int image_width,
	const torch::Tensor& campos,
	const bool prefiltered,
	const bool debug);

std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor>
prepareTransmittanceViewCUDA(
	const torch::Tensor& means3D,
	const torch::Tensor& opacity,
	const torch::Tensor& scales,
	const torch::Tensor& rotations,
	const float scale_modifier,
	const torch::Tensor& cov3D_precomp,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx,
	const float tan_fovy,
	const int image_height,
	const int image_width,
	const bool prefiltered,
	const bool debug);

std::tuple<torch::Tensor, torch::Tensor>
queryTransmittanceViewCUDA(
	const torch::Tensor& points3D,
	const torch::Tensor& geomBuffer,
	const torch::Tensor& binningBuffer,
	const torch::Tensor& tileBuffer,
	const int P,
	const int num_rendered,
	const torch::Tensor& viewmatrix,
	const torch::Tensor& projmatrix,
	const float tan_fovx,
	const float tan_fovy,
	const int image_height,
	const int image_width,
	const bool prefiltered,
	const float early_exit_t,
	const bool debug);

torch::Tensor markVisible(
		torch::Tensor& means3D,
		torch::Tensor& viewmatrix,
		torch::Tensor& projmatrix);