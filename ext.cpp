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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA);
  m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA);
  // Forward-only Marching-Tetrahedra transmittance query (no backward).
  m.def("evaluate_transmittance_single_view", &evaluateTransmittancefromSingleView);
  // Legacy GGGS spelling (including their "signle" typo) for callers ported
  // verbatim from GGGS's mesh_extract_tetrahedra.py / gaussian_renderer.
  m.def("evaluate_transmittance_from_signle_view", &evaluateTransmittancefromSingleView);
  m.def("prepare_transmittance_view", &prepareTransmittanceViewCUDA);
  m.def("query_transmittance_view", &queryTransmittanceViewCUDA);
  m.def("mark_visible", &markVisible);
  m.def("count_gaussians", &CountGaussiansCUDA);
  m.def("visi_gaussians", &VisiGaussiansCUDA);
  m.def("visi_gaussians_acc", &VisiGaussiansAccCUDA);
  m.def("compute_3d_filter", &Compute3DFilterCUDA);
  m.def("fused_bilateral_ncc_forward", &FusedBilateralNCCForwardCUDA);
  m.def("fused_bilateral_ncc_backward", &FusedBilateralNCCBackwardCUDA);
  m.def("sparse_adam_step", &SparseAdamStepCUDA);
  m.def("fused_ssim_forward", &FusedSSIMForwardCUDA);
  m.def("fused_ssim_backward", &FusedSSIMBackwardCUDA);
}