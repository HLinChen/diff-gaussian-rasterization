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

#include <torch/extension.h>
#include "rasterize_points.h"
#include "cuda_rasterizer/fused_mv_geo.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA);
  using pybind11::arg;
  m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA,
        arg("background"), arg("means3D"), arg("radii"), arg("colors"),
        arg("normals"), arg("sh_objs"), arg("scales"), arg("rotations"),
        arg("scale_modifier"), arg("cov3D_precomp"), arg("viewmatrix"), arg("projmatrix"),
        arg("dirs"), arg("tan_fovx"), arg("tan_fovy"), arg("dL_dout_color"),
        arg("sh"), arg("degree"), arg("campos"), arg("geomBuffer"),
        arg("R"), arg("binningBuffer"), arg("imageBuffer"), arg("alpha"),
        arg("depth"), arg("inside"), arg("debug"), arg("median_valid"),
        arg("dL_dout_median_depth"), arg("return_median_depth"), arg("median_depth_opacity_grad"), arg("median_depth_densify_grad"),
        arg("kernel_size"), arg("use_analytic_normal"), arg("sh_dc"), arg("sh_rest"),
        arg("need_densify_grad") = true);
  // Forward-only Marching-Tetrahedra transmittance query (no backward).
  m.def("evaluate_transmittance_single_view", &evaluateTransmittancefromSingleView);
  // Legacy GGGS spelling (including their "signle" typo) for callers ported
  // verbatim from GGGS's mesh_extract_tetrahedra.py / gaussian_renderer.
  m.def("evaluate_transmittance_from_signle_view", &evaluateTransmittancefromSingleView);
  m.def("prepare_transmittance_view", &prepareTransmittanceViewCUDA,
        arg("means3D"), arg("opacity"), arg("scales"), arg("rotations"), arg("scale_modifier"),
        arg("cov3D_precomp"), arg("viewmatrix"), arg("projmatrix"), arg("tan_fovx"), arg("tan_fovy"),
        arg("image_height"), arg("image_width"), arg("prefiltered"), arg("debug"), arg("compact") = false);
  m.def("query_transmittance_sign_inplace", &queryTransmittanceSignInplaceCUDA,
        arg("points3D"), arg("geomBuffer"), arg("binningBuffer"), arg("tileBuffer"), arg("P"),
        arg("num_rendered"), arg("viewmatrix"), arg("projmatrix"), arg("tan_fovx"), arg("tan_fovy"),
        arg("image_height"), arg("image_width"), arg("prefiltered"), arg("early_exit_t"), arg("debug"),
        arg("sign_state"), arg("iso_level"), arg("active_idx") = pybind11::none());
  m.def("query_transmittance_view", &queryTransmittanceViewCUDA);
  m.def("mark_visible", &markVisible);
  m.def("count_gaussians", &CountGaussiansCUDA);
  m.def("visi_gaussians", &VisiGaussiansCUDA);
  m.def("visi_gaussians_acc", &VisiGaussiansAccCUDA);
  m.def("compute_3d_filter", &Compute3DFilterCUDA);
  m.def("fused_mv_geo_filter", &FusedMvGeoFilterCUDA,
        arg("depth_ref"), arg("valid_ref"), arg("depth_n"), arg("alpha_n"), arg("valid_n"),
        arg("K_ref_inv"), arg("rel_R"), arg("rel_t"), arg("K_n"), arg("inv_rel_R"), arg("inv_rel_t"),
        arg("K_ref"), arg("near_plane"), arg("pixel_noise_th"), arg("max_rel_depth"), arg("alpha_thr"),
        arg("max_samples"), arg("seed"), arg("use_device_subsample"), arg("world_poses") = pybind11::none());
  m.def("fused_bilateral_ncc_forward", &FusedBilateralNCCForwardCUDA,
        arg("gray_ref"), arg("gray_nei"), arg("uv_ref"), arg("offsets"), arg("K_ref_inv"),
        arg("K_nei"), arg("R_rel"), arg("t_rel"), arg("n_cam_ref"), arg("d_plane"), arg("w_geo"),
        arg("geo_ok"), arg("center_idx"), arg("bilateral"), arg("sigma_color"), arg("ncc_min_corr"),
        arg("ncc_min_var"), arg("ncc_square"), arg("eps"), arg("n_actual_dev") = pybind11::none());
  m.def("fused_bilateral_ncc_backward", &FusedBilateralNCCBackwardCUDA,
        arg("gray_ref"), arg("gray_nei"), arg("uv_ref"), arg("offsets"), arg("K_ref_inv"),
        arg("K_nei"), arg("R_rel"), arg("t_rel"), arg("n_cam_ref"), arg("d_plane"), arg("w_geo"),
        arg("valid_mask"), arg("dL_dresid"), arg("center_idx"), arg("bilateral"), arg("sigma_color"),
        arg("ncc_square"), arg("eps"), arg("n_actual_dev") = pybind11::none());
  m.def("sparse_adam_step", &SparseAdamStepCUDA);
  m.def("fused_ssim_forward", &FusedSSIMForwardCUDA);
  m.def("fused_ssim_backward", &FusedSSIMBackwardCUDA);
}
