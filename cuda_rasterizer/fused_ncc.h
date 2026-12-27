#pragma once
#include <torch/extension.h>
#include <c10/util/Optional.h>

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
	const float eps,
	c10::optional<torch::Tensor> n_actual_dev = c10::nullopt);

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
	const float eps,
	c10::optional<torch::Tensor> n_actual_dev = c10::nullopt);
