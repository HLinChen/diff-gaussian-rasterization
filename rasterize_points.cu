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

#include <math.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <iostream>
#include <tuple>
#include <stdio.h>
#include <cuda_runtime_api.h>
#include <memory>
#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/auxiliary.h"
#include "cuda_rasterizer/rasterizer_impl.h"
#include <fstream>
#include <string>
#include <functional>

std::function<char*(size_t N)> resizeFunctional(torch::Tensor& t) {
    auto lambda = [&t](size_t N) {
        t.resize_({(long long)N});
		return reinterpret_cast<char*>(t.contiguous().data_ptr());
    };
    return lambda;
}

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess) 
   {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}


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
	const bool geo_only)
{
  if (means3D.ndimension() != 2 || means3D.size(1) != 3) {
    AT_ERROR("means3D must have dimensions (num_points, 3)");
  }

  const int P = means3D.size(0);
  const int H = image_height;
  const int W = image_width;

  auto int_opts = means3D.options().dtype(torch::kInt32);
  auto float_opts = means3D.options().dtype(torch::kFloat32);

  torch::Tensor out_color = torch::full({OUTPUT_CHANNELS, H, W}, 0.0, float_opts);
  // GGGS continuous median depth (camera-z, same convention as out_color[3:4])
  // and its validity mask.  Allocated empty when not requested so that the
  // default path costs nothing.
  torch::Tensor out_median_depth = return_median_depth
      ? torch::empty({1, H, W}, float_opts) : torch::empty({0}, float_opts);
  torch::Tensor out_median_valid = return_median_depth
      ? torch::empty({1, H, W}, float_opts) : torch::empty({0}, float_opts);
  torch::Tensor radii = torch::empty({P}, means3D.options().dtype(torch::kInt32));
  
  torch::Device device(torch::kCUDA);
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);
  
  int rendered = 0;
  if(P != 0)
  {
	  int M = 0;
	  if(sh.size(0) != 0)
	  {
		M = sh.size(1);
      }
	  const bool use_split_sh = (sh_dc.numel() > 0);
	  const int M_rest = (use_split_sh && sh_rest.numel() > 0) ? sh_rest.size(1) : 0;
	  if (use_split_sh) {
		TORCH_CHECK(sh_dc.size(0) == P && sh_dc.numel() == P * 3, "sh_dc must have shape [P, 1, 3]");
		if (degree > 0) {
			const int req_rest = (degree + 1) * (degree + 1) - 1;
			TORCH_CHECK(sh_rest.numel() > 0 && sh_rest.size(0) == P && M_rest >= req_rest,
						"sh_rest must have shape [P, >= (deg+1)^2-1, 3] when degree > 0");
		}
	  }

	  rendered = CudaRasterizer::Rasterizer::forward(
	    geomFunc,
		binningFunc,
		imgFunc,
	    P, degree, M,
		background.contiguous().data<float>(),
		W, H,
		means3D.contiguous().data<float>(),
		sh.numel() > 0 ? sh.contiguous().data_ptr<float>() : nullptr,
		colors.numel() > 0 ? colors.contiguous().data<float>() : nullptr,
		normals.numel() > 0 ? normals.contiguous().data<float>() : nullptr,
		sh_objs.numel() > 0 ? sh_objs.contiguous().data_ptr<float>() : nullptr,
		opacity.contiguous().data<float>(), 
		scales.numel() > 0 ? scales.contiguous().data_ptr<float>() : nullptr,
		scale_modifier,
		rotations.numel() > 0 ? rotations.contiguous().data_ptr<float>() : nullptr,
		cov3D_precomp.numel() > 0 ? cov3D_precomp.contiguous().data<float>() : nullptr, 
		viewmatrix.contiguous().data<float>(), 
		projmatrix.contiguous().data<float>(),
		dirs.numel() > 0 ? dirs.contiguous().data<float>() : nullptr,
		campos.contiguous().data<float>(),
		tan_fovx,
		tan_fovy,
		kernel_size,
		prefiltered,
		out_color.contiguous().data<float>(),
		return_median_depth ? out_median_depth.contiguous().data<float>() : nullptr,
		return_median_depth ? out_median_valid.contiguous().data<float>() : nullptr,
		radii.contiguous().data<int>(),
		inside.numel() > 0 ? inside.contiguous().data_ptr<bool>() : nullptr,
		return_median_depth,
		use_analytic_normal,
		debug,
		use_split_sh ? sh_dc.contiguous().data_ptr<float>() : nullptr,
		(use_split_sh && sh_rest.numel() > 0) ? sh_rest.contiguous().data_ptr<float>() : nullptr,
		M_rest,
		geo_only);
  }
  else if (return_median_depth)
  {
      // No tile kernel runs for an empty scene.
      out_median_depth.zero_();
      out_median_valid.zero_();
  }
  return std::make_tuple(rendered, out_color, radii, geomBuffer, binningBuffer, imgBuffer, out_median_depth, out_median_valid);
}

//CountGaussian_cuda split 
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
	const bool f_count)
{
  if (means3D.ndimension() != 2 || means3D.size(1) != 3) {
    AT_ERROR("means3D must have dimensions (num_points, 3)");
  }
  
  const int P = means3D.size(0);
  const int H = image_height;
  const int W = image_width;

  auto int_opts = means3D.options().dtype(torch::kInt32);
  auto float_opts = means3D.options().dtype(torch::kFloat32);

  torch::Tensor out_color = torch::full({NUM_CHANNELS, H, W}, 0.0, float_opts);
  torch::Tensor radii = torch::full({P}, 0, means3D.options().dtype(torch::kInt32));
  torch::Device device(torch::kCUDA);
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);

  //initilize  gaussians_count and important_score 
  torch::Tensor gaussians_count = torch::full({P}, 0, means3D.options().dtype(torch::kInt32));
  torch::Tensor important_score = torch::full({P}, 0.0, float_opts);

  int rendered = 0;
  if(P != 0)
  {
	  int M = 0;
	  if(sh.size(0) != 0)
	  {
		M = sh.size(1);
      }
	// overloaded forward, added gaussians_count, important_score
	  rendered = CudaRasterizer::Rasterizer::forwardCount(
	    geomFunc,
		binningFunc,
		imgFunc,
	    P, degree, M,
		background.contiguous().data<float>(),
		W, H,
		means3D.contiguous().data<float>(),
		sh.contiguous().data_ptr<float>(),
		colors.contiguous().data<float>(), 
		opacity.contiguous().data<float>(), 
		scales.contiguous().data_ptr<float>(),
		scale_modifier,
		rotations.contiguous().data_ptr<float>(),
		cov3D_precomp.contiguous().data<float>(), 
		viewmatrix.contiguous().data<float>(), 
		projmatrix.contiguous().data<float>(),
		campos.contiguous().data<float>(),
		tan_fovx,
		tan_fovy,
		prefiltered,
		out_color.contiguous().data<float>(),
		gaussians_count.contiguous().data<int>(),
		important_score.contiguous().data<float>(),
		radii.contiguous().data<int>(),
		debug);
  }
  return std::make_tuple(gaussians_count, important_score, rendered, out_color, radii, geomBuffer, binningBuffer, imgBuffer);
}


//VisiGaussian_cuda split 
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
	const bool f_count)
{
  if (means3D.ndimension() != 2 || means3D.size(1) != 3) {
    AT_ERROR("means3D must have dimensions (num_points, 3)");
  }
  
  const int P = means3D.size(0);
  const int H = image_height;
  const int W = image_width;

  auto int_opts = means3D.options().dtype(torch::kInt32);
  auto float_opts = means3D.options().dtype(torch::kFloat32);

  torch::Tensor out_color = torch::full({NUM_CHANNELS, H, W}, 0.0, float_opts);
  torch::Tensor radii = torch::full({P}, 0, means3D.options().dtype(torch::kInt32));
  torch::Device device(torch::kCUDA);
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);

  //initilize  gaussians_count and important_score 
  torch::Tensor gaussians_count = torch::full({P}, 0, means3D.options().dtype(torch::kInt32));
  torch::Tensor important_score = torch::full({P}, 0.0, float_opts);

  int rendered = 0;
  if(P != 0)
  {
	  int M = 0;
	  if(sh.size(0) != 0)
	  {
		M = sh.size(1);
      }
	// overloaded forward, added gaussians_count, important_score
	  rendered = CudaRasterizer::Rasterizer::forwardVisi(
	    geomFunc,
		binningFunc,
		imgFunc,
	    P, degree, M,
		background.contiguous().data<float>(),
		W, H,
		means3D.contiguous().data<float>(),
		sh.contiguous().data_ptr<float>(),
		colors.contiguous().data<float>(), 
		opacity.contiguous().data<float>(), 
		scales.contiguous().data_ptr<float>(),
		scale_modifier,
		rotations.contiguous().data_ptr<float>(),
		cov3D_precomp.contiguous().data<float>(), 
		viewmatrix.contiguous().data<float>(), 
		projmatrix.contiguous().data<float>(),
		campos.contiguous().data<float>(),
		tan_fovx,
		tan_fovy,
		prefiltered,
		out_color.contiguous().data<float>(),
		gaussians_count.contiguous().data<int>(),
		important_score.contiguous().data<float>(),
		radii.contiguous().data<int>(),
		debug);
  }
  return std::make_tuple(gaussians_count, important_score, rendered, out_color, radii, geomBuffer, binningBuffer, imgBuffer);
}


//VisiGaussian_cuda split 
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
	const bool f_count)
{
  if (means3D.ndimension() != 2 || means3D.size(1) != 3) {
    AT_ERROR("means3D must have dimensions (num_points, 3)");
  }
  
  const int P = means3D.size(0);
  const int H = image_height;
  const int W = image_width;

  auto int_opts = means3D.options().dtype(torch::kInt32);
  auto float_opts = means3D.options().dtype(torch::kFloat32);

  torch::Tensor radii = torch::full({P}, 0, means3D.options().dtype(torch::kInt32));
  torch::Device device(torch::kCUDA);
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));
  std::function<char*(size_t)> geomFunc = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> imgFunc = resizeFunctional(imgBuffer);

  //initilize  gaussians_count 
  torch::Tensor gaussians_count = torch::full({P}, 0, means3D.options().dtype(torch::kInt32));

  int rendered = 0;
  if(P != 0)
  {
	  int M = 0;
	  if(sh.size(0) != 0)
	  {
		M = sh.size(1);
      }
	// overloaded forward, added gaussians_count
	  rendered = CudaRasterizer::Rasterizer::forwardVisiAcc(
	    geomFunc,
		binningFunc,
		imgFunc,
	    P, degree, M,
		W, H,
		means3D.contiguous().data<float>(),
		sh.contiguous().data_ptr<float>(),
		colors.contiguous().data<float>(), 
		opacity.contiguous().data<float>(), 
		scales.contiguous().data_ptr<float>(),
		scale_modifier,
		rotations.contiguous().data_ptr<float>(),
		cov3D_precomp.contiguous().data<float>(), 
		viewmatrix.contiguous().data<float>(), 
		projmatrix.contiguous().data<float>(),
		campos.contiguous().data<float>(),
		tan_fovx,
		tan_fovy,
		prefiltered,
		gaussians_count.contiguous().data<int>(),
		radii.contiguous().data<int>(),
		debug);
  }
  return std::make_tuple(gaussians_count, rendered, radii, geomBuffer, binningBuffer, imgBuffer);
}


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
	const torch::Tensor& sh_rest,
	const bool need_densify_grad)
{
  const int P = means3D.size(0);
  const int H = dL_dout_color.size(1);
  const int W = dL_dout_color.size(2);

  // Only run the median-depth backward when the forward actually produced a
  // median AND an upstream gradient for it exists.
  const bool do_median = return_median_depth
      && median_valid.numel() > 0
      && dL_dout_median_depth.numel() > 0;
  
  int M = 0;
  if(sh.size(0) != 0)
  {	
	M = sh.size(1);
  }
  const bool use_split_sh = (sh_dc.numel() > 0);
  const int M_rest = (use_split_sh && sh_rest.numel() > 0) ? sh_rest.size(1) : 0;
  if (use_split_sh) {
	TORCH_CHECK(sh_dc.size(0) == P && sh_dc.numel() == P * 3, "sh_dc must have shape [P, 1, 3]");
	if (degree > 0) {
		const int req_rest = (degree + 1) * (degree + 1) - 1;
		TORCH_CHECK(sh_rest.numel() > 0 && sh_rest.size(0) == P && M_rest >= req_rest,
					"sh_rest must have shape [P, >= (deg+1)^2-1, 3] when degree > 0");
	}
  }

  torch::Tensor dL_dmeans3D = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dxyz_view = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dmeans2D = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dmeans2D_densify = need_densify_grad
      ? torch::zeros({P, 3}, means3D.options()) : torch::empty({0}, means3D.options());
  torch::Tensor dL_dcolors = torch::zeros({P, NUM_CHANNELS}, means3D.options());
  torch::Tensor dL_ddepths = torch::zeros({P, 1}, means3D.options());
  torch::Tensor dL_dnormals = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_dobjects= torch::zeros({P, NUM_OBJECTS}, means3D.options());
  torch::Tensor dL_dconic = torch::zeros({P, 2, 2}, means3D.options());
  torch::Tensor dL_dopacity = torch::zeros({P, 1}, means3D.options());
  torch::Tensor dL_dcov3D = (cov3D_precomp.numel() > 0)
      ? torch::zeros({P, 6}, means3D.options()) : torch::empty({0}, means3D.options());
  torch::Tensor dL_dsh = use_split_sh ? torch::empty({0}, means3D.options()) : torch::zeros({P, M, 3}, means3D.options());
  torch::Tensor dL_dsh_dc = use_split_sh ? torch::zeros({P, 1, 3}, means3D.options()) : torch::empty({0}, means3D.options());
  torch::Tensor dL_dsh_rest = (use_split_sh && M_rest > 0) ? torch::zeros({P, M_rest, 3}, means3D.options()) : torch::empty({0}, means3D.options());
  torch::Tensor dL_dscales = torch::zeros({P, 3}, means3D.options());
  torch::Tensor dL_drotations = torch::zeros({P, 4}, means3D.options());
  // Internal scratch: dL/d(ray_plane) = dL/d{px, py, tc, rsigma}.  Folded into
  // dL_dmeans3D / dL_dcov3D (-> dL_dscales / dL_drotations) by
  // BACKWARD::preprocess; never returned to Python.
  torch::Tensor dL_dray_planes = do_median
      ? torch::zeros({P, 4}, means3D.options()) : torch::empty({0}, means3D.options());
  // Internal scratch: dL/d(analytic ray-plane normal).  Folded into
  // dL_dmeans3D / dL_dcov3D (-> dL_dscales / dL_drotations) by
  // BACKWARD::preprocess; never returned to Python.
  torch::Tensor dL_dray_plane_normals = use_analytic_normal
      ? torch::zeros({P, 3}, means3D.options()) : torch::empty({0}, means3D.options());

  if(P != 0)
  {
	  CudaRasterizer::Rasterizer::backward(P, degree, M, R,
	  background.contiguous().data<float>(),
	  W, H, 
	  means3D.contiguous().data<float>(),
	  sh.numel() > 0 ? sh.contiguous().data<float>() : nullptr,
	  colors.numel() > 0 ? colors.contiguous().data<float>() : nullptr,
	  normals.numel() > 0 ? normals.contiguous().data<float>() : nullptr,
	  sh_objs.numel() > 0 ? sh_objs.contiguous().data<float>() : nullptr,
	  alpha.contiguous().data<float>(),
	  depth.contiguous().data<float>(),
	  scales.numel() > 0 ? scales.data_ptr<float>() : nullptr,
	  scale_modifier,
	  rotations.numel() > 0 ? rotations.data_ptr<float>() : nullptr,
	  cov3D_precomp.numel() > 0 ? cov3D_precomp.contiguous().data<float>() : nullptr,
	  viewmatrix.contiguous().data<float>(),
	  projmatrix.contiguous().data<float>(),
	  dirs.numel() > 0 ? dirs.contiguous().data<float>() : nullptr,
	  campos.contiguous().data<float>(),
	  tan_fovx,
	  tan_fovy,
	  kernel_size,
	  radii.contiguous().data<int>(),
	  reinterpret_cast<char*>(geomBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(binningBuffer.contiguous().data_ptr()),
	  reinterpret_cast<char*>(imageBuffer.contiguous().data_ptr()),
	  dL_dout_color.contiguous().data<float>(),
	  do_median ? median_valid.contiguous().data<float>() : nullptr,
	  do_median ? dL_dout_median_depth.contiguous().data<float>() : nullptr,
	  dL_dmeans2D.contiguous().data<float>(),
	  need_densify_grad ? dL_dmeans2D_densify.data_ptr<float>() : nullptr,
	  dL_dconic.contiguous().data<float>(),  
	  dL_dopacity.contiguous().data<float>(),
	  dL_dcolors.contiguous().data<float>(),
	  dL_ddepths.contiguous().data<float>(),
	  dL_dnormals.contiguous().data<float>(),
	  dL_dobjects.contiguous().data<float>(),
	  dL_dmeans3D.contiguous().data<float>(),
	  dL_dxyz_view.contiguous().data<float>(),
	  dL_dcov3D.numel() > 0 ? dL_dcov3D.contiguous().data<float>() : nullptr,
	  dL_dsh.numel() > 0 ? dL_dsh.contiguous().data<float>() : nullptr,
	  dL_dscales.contiguous().data<float>(),
	  dL_drotations.contiguous().data<float>(),
	  do_median ? dL_dray_planes.contiguous().data<float>() : nullptr,
	  use_analytic_normal ? dL_dray_plane_normals.contiguous().data<float>() : nullptr,
	  inside.numel() > 0 ? inside.contiguous().data_ptr<bool>() : nullptr,
	  do_median,
	  median_depth_opacity_grad,
	  do_median && median_depth_densify_grad,
	  use_analytic_normal,
	  debug,
	  use_split_sh ? sh_dc.contiguous().data_ptr<float>() : nullptr,
	  (use_split_sh && sh_rest.numel() > 0) ? sh_rest.contiguous().data_ptr<float>() : nullptr,
	  M_rest,
	  dL_dsh_dc.numel() > 0 ? dL_dsh_dc.contiguous().data_ptr<float>() : nullptr,
	  dL_dsh_rest.numel() > 0 ? dL_dsh_rest.contiguous().data_ptr<float>() : nullptr);
  }

  return std::make_tuple(dL_dmeans2D, dL_dmeans2D_densify, dL_dcolors, dL_dnormals, dL_dobjects, dL_dopacity, dL_dmeans3D, dL_dcov3D, dL_dsh, dL_dscales, dL_drotations, dL_dsh_dc, dL_dsh_rest);
}

// Forward-only GGGS transmittance query (Marching Tetrahedra extraction).
// There is NO backward: use this under @torch.no_grad().
//
// INVARIANT #2: unlike GGGS's evaluateTransmittancefromSingleView, this binding
// has no kernel_size argument at all.  The CUDA driver hardcodes 0.0f so the
// 2D conic alpha stays consistent with ray_plane.rsigma (undilated cov3D).
static int64_t transmittanceTileCount(int width, int height)
{
  TORCH_CHECK(width > 0 && height > 0, "invalid transmittance image dimensions");
  const int64_t tiles = (1 + (width - 1LL) / BLOCK_X) * (1 + (height - 1LL) / BLOCK_Y);
  TORCH_CHECK(tiles <= INT_MAX, "transmittance tile grid exceeds INT_MAX");
  return tiles;
}

static void checkTransmittanceInputs(
    const torch::Tensor& means, const torch::Tensor& opacity,
    const torch::Tensor& scales, const torch::Tensor& rotations, const torch::Tensor& cov,
    const torch::Tensor& view, const torch::Tensor& proj, int width, int height)
{
  transmittanceTileCount(width, height);
  // in_frustum uses signed 3*i indexing.
  TORCH_CHECK(means.is_cuda() && means.dim() == 2 && means.size(1) == 3 &&
              means.size(0) <= INT_MAX / 3, "expected CUDA means [P,3] with 32-bit xyz indexing");
  const int64_t P = means.size(0);
  TORCH_CHECK(opacity.numel() == P && view.numel() == 16 && proj.numel() == 16,
              "expected P opacities and 4x4 camera matrices");
  TORCH_CHECK((scales.numel() == 3*P && rotations.numel() == 4*P && !cov.numel()) ||
              (!scales.numel() && !rotations.numel() && cov.numel() == 6*P),
              "expected P scale/rotation pairs or P packed covariances");
  for (auto t : {&opacity, &scales, &rotations, &cov, &view, &proj})
    TORCH_CHECK(!t->numel() || t->device() == means.device(),
                "nonempty transmittance inputs must be on the same CUDA device");
}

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
	const bool debug)
{
  checkTransmittanceInputs(means3D, opacity, scales, rotations, cov3D_precomp,
                            viewmatrix, projmatrix, image_width, image_height);
  TORCH_CHECK(points3D.device() == means3D.device() && points3D.dim() == 2 &&
              points3D.size(1) == 3 && points3D.size(0) <= INT_MAX / 3,
              "expected query points [N,3] with 32-bit xyz indexing on the Gaussian device");
  const c10::cuda::CUDAGuard guard(means3D.device());
  const int PN = points3D.size(0);
  const int P  = means3D.size(0);
  const int H  = image_height;
  const int W  = image_width;

  auto float_opts = means3D.options().dtype(torch::kFloat32);
  auto bool_opts  = means3D.options().dtype(torch::kBool);

  // Outside points keep T == 0 and inside == false; they must be excluded by
  // the caller (the `inside` mask is returned for exactly this purpose).
  torch::Tensor out_transmittance = torch::full({PN}, 0.0, float_opts);
  torch::Tensor inside            = torch::full({PN}, false, bool_opts);

  torch::Device device(torch::kCUDA);
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer           = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer        = torch::empty({0}, options.device(device));
  torch::Tensor pointBuffer          = torch::empty({0}, options.device(device));
  torch::Tensor point_binningBuffer  = torch::empty({0}, options.device(device));
  torch::Tensor tileBuffer           = torch::empty({0}, options.device(device));
  torch::Tensor duplicatedtileBuffer = torch::empty({0}, options.device(device));

  std::function<char*(size_t)> geomFunc           = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc        = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> pointFunc          = resizeFunctional(pointBuffer);
  std::function<char*(size_t)> point_binningFunc  = resizeFunctional(point_binningBuffer);
  std::function<char*(size_t)> tileFunc           = resizeFunctional(tileBuffer);
  std::function<char*(size_t)> duplicatedtileFunc = resizeFunctional(duplicatedtileBuffer);

  int rendered = 0;
  if (P != 0 && PN != 0)
  {
    rendered = CudaRasterizer::Rasterizer::evaluateTransmittance(
      geomFunc,
      binningFunc,
      pointFunc,
      point_binningFunc,
      tileFunc,
      duplicatedtileFunc,
      PN, P,
      W, H,
      points3D.contiguous().data_ptr<float>(),
      means3D.contiguous().data_ptr<float>(),
      opacity.contiguous().data_ptr<float>(),
      scales.contiguous().data_ptr<float>(),
      scale_modifier,
      rotations.contiguous().data_ptr<float>(),
      cov3D_precomp.contiguous().data_ptr<float>(),
      viewmatrix.contiguous().data_ptr<float>(),
      projmatrix.contiguous().data_ptr<float>(),
      campos.contiguous().data_ptr<float>(),
      tan_fovx,
      tan_fovy,
      prefiltered,
      out_transmittance.contiguous().data_ptr<float>(),
      inside.contiguous().data_ptr<bool>(),
      debug, at::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return std::make_tuple(rendered, out_transmittance, inside);
}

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
	const bool debug,
	const bool compact)
{
  checkTransmittanceInputs(means3D, opacity, scales, rotations, cov3D_precomp,
                            viewmatrix, projmatrix, image_width, image_height);
  const c10::cuda::CUDAGuard guard(means3D.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int P = means3D.size(0);
  torch::Device device(torch::kCUDA);
  torch::TensorOptions options(torch::kByte);
  torch::Tensor geomBuffer    = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor tileBuffer    = torch::empty({0}, options.device(device));

  std::function<char*(size_t)> geomFunc    = resizeFunctional(geomBuffer);
  std::function<char*(size_t)> binningFunc = resizeFunctional(binningBuffer);
  std::function<char*(size_t)> tileFunc    = resizeFunctional(tileBuffer);

  int rendered = 0;
  if (P != 0)
  {
    rendered = CudaRasterizer::Rasterizer::prepareTransmittanceView(
      geomFunc, binningFunc, tileFunc,
      P, image_width, image_height,
      means3D.contiguous().data_ptr<float>(),
      opacity.contiguous().data_ptr<float>(),
      scales.contiguous().data_ptr<float>(),
      scale_modifier,
      rotations.contiguous().data_ptr<float>(),
      cov3D_precomp.contiguous().data_ptr<float>(),
      viewmatrix.contiguous().data_ptr<float>(),
      projmatrix.contiguous().data_ptr<float>(),
      tan_fovx, tan_fovy, prefiltered, debug, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  if (compact) {
    auto packed = torch::empty({0}, geomBuffer.options());
    auto list = torch::empty({0}, binningBuffer.options());
    const int visible = CudaRasterizer::Rasterizer::compactTransmittanceView(
        reinterpret_cast<char*>(geomBuffer.data_ptr()), reinterpret_cast<char*>(binningBuffer.data_ptr()),
        P, rendered, resizeFunctional(packed), resizeFunctional(list), debug, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // A rank-two opaque byte buffer carries the compact count without changing
    // the prepared-view tuple. The data layout is still structure-of-arrays.
    return std::make_tuple(rendered, packed.view({40, visible}), list, tileBuffer);
  }
  return std::make_tuple(rendered, geomBuffer, binningBuffer, tileBuffer);
}

static void runPreparedQuery(
    const torch::Tensor& points, const torch::Tensor& geometry,
    const torch::Tensor& bins, const torch::Tensor& tiles, int P, int rendered,
    const torch::Tensor& view, const torch::Tensor& proj, float tan_x, float tan_y,
    int height, int width, bool prefiltered, float early_exit_t, bool debug,
    float* T, bool* inside, TRANSMITTANCE::SignUpdate signs)
{
  TORCH_CHECK(points.is_cuda() && points.dim() == 2 && points.size(1) == 3 &&
              points.size(0) <= INT_MAX / 3 && points.scalar_type() == torch::kFloat32,
              "points must be CUDA float32 [N,3]");
  const c10::cuda::CUDAGuard guard(points.device());
  TORCH_CHECK(P >= 0 && P <= INT_MAX / 3 && rendered >= 0, "invalid prepared dimensions");
  if (!P || !points.size(0)) return;
  for (auto t : {&geometry, &bins, &tiles, &view, &proj})
    TORCH_CHECK(t->device() == points.device(), "prepared view and points must share a device");
  TORCH_CHECK(view.numel() == 16 && proj.numel() == 16, "expected 4x4 view and projection");
  for (auto t : {&geometry, &bins, &tiles})
    TORCH_CHECK(t->is_contiguous() && t->scalar_type() == torch::kUInt8, "invalid view buffer");
  const int64_t num_tiles = transmittanceTileCount(width, height);
  TORCH_CHECK(tiles.numel() == 8 * num_tiles && bins.numel() >= 4LL * rendered,
              "prepared buffer size mismatch");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(tiles.data_ptr()) % alignof(uint2) == 0 &&
              reinterpret_cast<uintptr_t>(bins.data_ptr()) % alignof(uint32_t) == 0,
              "misaligned prepared tile or index buffer");
  int visible = -1;
  if (geometry.dim() == 2) {
    TORCH_CHECK(geometry.size(0) == 40 && geometry.size(1) <= P &&
                geometry.size(1) <= rendered && (geometry.size(1) > 0 || !rendered) &&
                bins.numel() == 4LL * rendered &&
                reinterpret_cast<uintptr_t>(geometry.data_ptr()) % alignof(float4) == 0,
                "invalid compact geometry");
    visible = geometry.size(1);
  } else {
    TORCH_CHECK(geometry.dim() == 1 &&
                geometry.nbytes() == CudaRasterizer::required<CudaRasterizer::GeometryState>(P, true) &&
                reinterpret_cast<uintptr_t>(geometry.data_ptr()) % 128 == 0,
                "invalid full geometry");
  }
  auto pointBuffer = torch::empty({0}, tiles.options());
  auto scratch = torch::empty({0}, tiles.options());
  auto duplicated = torch::empty({0}, tiles.options());
  CudaRasterizer::Rasterizer::queryTransmittanceView(
      reinterpret_cast<char*>(geometry.data_ptr()), reinterpret_cast<char*>(bins.data_ptr()),
      reinterpret_cast<char*>(tiles.data_ptr()), resizeFunctional(pointBuffer),
      resizeFunctional(scratch), resizeFunctional(duplicated), points.size(0), P, rendered,
      width, height, points.contiguous().data_ptr<float>(), view.contiguous().data_ptr<float>(),
      proj.contiguous().data_ptr<float>(), tan_x, tan_y, prefiltered, T, inside, early_exit_t,
      debug, at::cuda::getCurrentCUDAStream(), visible, signs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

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
	const bool debug)
{
  auto T = torch::zeros({points3D.size(0)}, points3D.options().dtype(torch::kFloat32));
  auto inside = torch::zeros({points3D.size(0)}, points3D.options().dtype(torch::kBool));
  runPreparedQuery(points3D, geomBuffer, binningBuffer, tileBuffer, P, num_rendered,
      viewmatrix, projmatrix, tan_fovx, tan_fovy, image_height, image_width, prefiltered,
      early_exit_t, debug, T.data_ptr<float>(), inside.data_ptr<bool>(), {});
  return std::make_tuple(T, inside);
}

void queryTransmittanceSignInplaceCUDA(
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
	const bool debug,
	const torch::Tensor& sign_state,
	const float iso_level,
	c10::optional<torch::Tensor> active_idx)
{
  const int64_t n = points3D.size(0);
  TORCH_CHECK(sign_state.device() == points3D.device() && sign_state.is_contiguous() &&
              sign_state.scalar_type() == torch::kUInt8 && sign_state.dim() == 1 &&
              (n == 0 || sign_state.numel() > 0), "expected contiguous uint8 sign_state on point device");
  TORCH_CHECK(std::isfinite(iso_level) && early_exit_t <= iso_level,
              "sign early_exit_t must not exceed the finite iso_level");
  TRANSMITTANCE::SignUpdate signs;
  signs.state = sign_state.data_ptr<uint8_t>();
  signs.size = sign_state.numel();
  signs.iso = iso_level;
  if (active_idx) {
    TORCH_CHECK(active_idx->device() == points3D.device() && active_idx->is_contiguous() &&
                active_idx->dim() == 1 && active_idx->numel() == n,
                "active_idx must contain one contiguous index per query point");
    if (active_idx->scalar_type() == torch::kInt64) signs.idx64 = active_idx->data_ptr<int64_t>();
    else signs.idx32 = active_idx->data_ptr<int32_t>();
  } else {
    TORCH_CHECK(signs.size == n, "sign_state must have one entry per query point without active_idx");
  }
  runPreparedQuery(points3D, geomBuffer, binningBuffer, tileBuffer, P, num_rendered,
      viewmatrix, projmatrix, tan_fovx, tan_fovy, image_height, image_width, prefiltered,
      early_exit_t, debug, nullptr, nullptr, signs);
}

torch::Tensor markVisible(
		torch::Tensor& means3D,
		torch::Tensor& viewmatrix,
		torch::Tensor& projmatrix)
{ 
  const int P = means3D.size(0);
  
  torch::Tensor present = torch::full({P}, false, means3D.options().dtype(at::kBool));
 
  if(P != 0)
  {
	CudaRasterizer::Rasterizer::markVisible(P,
		means3D.contiguous().data<float>(),
		viewmatrix.contiguous().data<float>(),
		projmatrix.contiguous().data<float>(),
		present.contiguous().data<bool>());
  }
  
  return present;
}