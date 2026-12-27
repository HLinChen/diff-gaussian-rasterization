#pragma once

#include <torch/extension.h>
#include <c10/util/Optional.h>

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
FusedMvGeoFilterCUDA(
    const torch::Tensor& depth_ref, const torch::Tensor& valid_ref,
    const torch::Tensor& depth_n, const torch::Tensor& alpha_n, const torch::Tensor& valid_n,
    const torch::Tensor& K_ref_inv, const torch::Tensor& rel_R, const torch::Tensor& rel_t,
    const torch::Tensor& K_n, const torch::Tensor& inv_rel_R, const torch::Tensor& inv_rel_t,
    const torch::Tensor& K_ref, float near_plane, float pixel_noise_th, float max_rel_depth,
    float alpha_thr, int max_samples, int64_t seed, bool use_device_subsample,
    c10::optional<torch::Tensor> world_poses = c10::nullopt);
