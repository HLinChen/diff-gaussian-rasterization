#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from typing import NamedTuple
import torch.nn as nn
import torch
from . import _C

# modification by VITA, Kevin 
# added the f_count, a count flag to count the number of time a guassian is activated.  



def cpu_deep_copy_tuple(input_tuple):
    copied_tensors = [item.cpu().clone() if isinstance(item, torch.Tensor) else item for item in input_tuple]
    return tuple(copied_tensors)


# ---------------------------------------------------------------------------
# Forward-only Marching-Tetrahedra transmittance query (GGGS stochastic solids)
# ---------------------------------------------------------------------------

def _transmittance_c_args(points, means3D, opacities, scales, rotations,
                          cov3D_precomp, raster_settings):
    """Argument tuple for _C.evaluate_transmittance_single_view.

    NOTE: there is deliberately no `kernel_size` here: the CUDA query path
    hardcodes 0.0f (INVARIANT #2) so that the 2D conic alpha matches the
    undilated 3D covariance used for ray_plane.rsigma.
    """
    return (
        points,
        means3D,
        opacities,
        scales,
        rotations,
        raster_settings.scale_modifier,
        cov3D_precomp,
        raster_settings.viewmatrix,
        raster_settings.projmatrix,
        raster_settings.tanfovx,
        raster_settings.tanfovy,
        raster_settings.image_height,
        raster_settings.image_width,
        raster_settings.campos,
        raster_settings.prefiltered,
        raster_settings.debug,
    )


def _evaluate_transmittance_single_view_raw(points, means3D, opacities, scales,
                                            rotations, cov3D_precomp,
                                            raster_settings):
    """Return (num_rendered, T [PN] float32, inside [PN] bool). Forward-only."""
    args = _transmittance_c_args(points, means3D, opacities, scales, rotations,
                                 cov3D_precomp, raster_settings)
    if raster_settings.debug:
        cpu_args = cpu_deep_copy_tuple(args)  # Copy them before they can be corrupted
        try:
            return _C.evaluate_transmittance_single_view(*args)
        except Exception as ex:
            torch.save(cpu_args, "snapshot_fw.dump")
            print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
            raise ex
    return _C.evaluate_transmittance_single_view(*args)


def _prepare_transmittance_inputs(points, scales, rotations, cov3D_precomp,
                                  raster_settings):
    if raster_settings is None:
        raise ValueError("evaluate_transmittance_single_view requires raster_settings")
    if ((scales is None or rotations is None) and cov3D_precomp is None) or (
        (scales is not None or rotations is not None) and cov3D_precomp is not None
    ):
        raise Exception("Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!")
    if scales is None:
        scales = torch.Tensor([])
    if rotations is None:
        rotations = torch.Tensor([])
    if cov3D_precomp is None:
        cov3D_precomp = torch.Tensor([])
    return scales, rotations, cov3D_precomp


@torch.no_grad()
def evaluate_transmittance_single_view(points, means3D, opacities, scales=None,
                                       rotations=None, cov3D_precomp=None,
                                       raster_settings=None):
    """Evaluate the GGGS stochastic-solid transmittance T(x) for query points.

    `points` is a single float32 [N, 3] tensor (or a list/tuple of such chunks,
    in which case a list of T chunks is returned).  The result is a float32 [N]
    tensor in [0, 1]; points outside the frustum / image are 0.0 (use
    `evaluate_transmittance_single_view_with_inside` to get the validity mask).

    There is NO autograd graph and NO backward kernel: extraction runs entirely
    under @torch.no_grad().
    """
    scales, rotations, cov3D_precomp = _prepare_transmittance_inputs(
        points, scales, rotations, cov3D_precomp, raster_settings)

    def one(p):
        if p.ndimension() != 2 or p.size(1) != 3:
            raise ValueError("points must have dimensions (num_points, 3)")
        _, T, _ = _evaluate_transmittance_single_view_raw(
            p.contiguous(), means3D, opacities, scales, rotations,
            cov3D_precomp, raster_settings)
        return T

    if isinstance(points, (list, tuple)):
        return [one(p) for p in points]
    return one(points)


@torch.no_grad()
def evaluate_transmittance_single_view_with_inside(points, means3D, opacities,
                                                   scales=None, rotations=None,
                                                   cov3D_precomp=None,
                                                   raster_settings=None):
    """Same as evaluate_transmittance_single_view, but also returns `inside`.

    Useful for Marching Tetrahedra: `sdf = max_over_views(T(x)) - 0.5` must
    ignore points whose `inside` mask is False in every view.
    """
    scales, rotations, cov3D_precomp = _prepare_transmittance_inputs(
        points, scales, rotations, cov3D_precomp, raster_settings)
    if points.ndimension() != 2 or points.size(1) != 3:
        raise ValueError("points must have dimensions (num_points, 3)")
    _, T, inside = _evaluate_transmittance_single_view_raw(
        points.contiguous(), means3D, opacities, scales, rotations,
        cov3D_precomp, raster_settings)
    return T, inside


@torch.no_grad()
def prepare_transmittance_view(means3D, opacities, scales=None, rotations=None,
                               cov3D_precomp=None, raster_settings=None, compact: bool = False):
    """Bin a frozen camera once. Compact views retain only visible geometry, IDs and tile ranges."""
    scales, rotations, cov3D_precomp = _prepare_transmittance_inputs(
        means3D, scales, rotations, cov3D_precomp, raster_settings)
    num_rendered, geomBuffer, binningBuffer, tileBuffer = _C.prepare_transmittance_view(
        means3D, opacities, scales, rotations,
        float(raster_settings.scale_modifier),
        cov3D_precomp,
        raster_settings.viewmatrix,
        raster_settings.projmatrix,
        float(raster_settings.tanfovx),
        float(raster_settings.tanfovy),
        int(raster_settings.image_height),
        int(raster_settings.image_width),
        bool(raster_settings.prefiltered),
        bool(raster_settings.debug), bool(compact),
    )
    return (int(num_rendered), int(means3D.size(0)), geomBuffer, binningBuffer, tileBuffer, raster_settings)


def _prepared_query_args(points, prepared_view, early_exit_t):
    num_rendered, P, geomBuffer, binningBuffer, tileBuffer, rs = prepared_view
    if points.ndimension() != 2 or points.size(1) != 3:
        raise ValueError("points must have dimensions (num_points, 3)")
    return (
        points.contiguous(),
        geomBuffer, binningBuffer, tileBuffer,
        int(P), int(num_rendered),
        rs.viewmatrix, rs.projmatrix,
        float(rs.tanfovx), float(rs.tanfovy),
        int(rs.image_height), int(rs.image_width),
        bool(rs.prefiltered),
        float(early_exit_t),
        bool(rs.debug),
    )


@torch.no_grad()
def query_transmittance_view(points, prepared_view, early_exit_t=0.0):
    """Return (T, inside) for a regular or compact prepared view."""
    return _C.query_transmittance_view(*_prepared_query_args(points, prepared_view, early_exit_t))


@torch.no_grad()
def query_transmittance_sign_inplace(points, prepared_view, sign_state, iso_level=0.5,
                                     active_idx=None, early_exit_t=0.0):
    """Accumulate the maximum sign over views, leaving out-of-frustum points untouched.

    sign_state is a contiguous CUDA uint8 vector (unseen=0, below=1, equal=2, above=3).
    Pass already-selected points and unique int32/int64 active_idx to scatter back
    into a larger state vector. Without active_idx, point i updates sign_state[i].
    """
    _C.query_transmittance_sign_inplace(
        *_prepared_query_args(points, prepared_view, early_exit_t), sign_state,
        float(iso_level), None if active_idx is None else active_idx.contiguous())
    return sign_state


@torch.no_grad()
def fused_mv_geo_filter(depth_ref, valid_ref, depth_n, alpha_n, valid_n, K_ref_inv,
                        rel_R, rel_t, K_n, inv_rel_R, inv_rel_t, K_ref, near_plane,
                        pixel_noise_th, max_rel_depth, alpha_thr, max_samples, seed,
                        use_device_subsample, world_poses=None):
    """Filter H x W reference pixels for detached multiview consistency.

    Supply FP32 depth, alpha and camera tensors, bool validity maps and column-vector
    relative poses. Fold reference alpha, normal, plane and grazing checks into valid_ref.
    The neighbor uses the reference code's four-tap erosion and align_corners=True.
    Set max_rel_depth <= 0 to match the cycle mask without an extra depth gate.

    To retain the original FP32 world-space operation order, pass world_poses [2,5,3]
    with rows [M[0], M[1], M[2], camera_center, t] for reference then neighbor.
    This mode uses the reference depth cutoff of 1e-4 and direct intrinsic division.
    Relative mode uses K_ref_inv and depth_ref > near_plane.

    Return (geo_idx, n_geo, err, out_idx, n_actual). Indices are flat int32 and
    counts are CUDA int32 [1]. geo_idx[:n_geo] is in row-major order. err is H x W
    with zeros on rejected pixels. With device sampling, out_idx has max_samples
    slots padded with zero. Pass n_actual as n_actual_dev to both NCC kernels.
    Without sampling, out_idx and n_actual alias geo_idx and n_geo.
    """
    inputs = (depth_ref, valid_ref, depth_n, alpha_n, valid_n, K_ref_inv,
              rel_R, rel_t, K_n, inv_rel_R, inv_rel_t, K_ref)
    return _C.fused_mv_geo_filter(
        *(t.contiguous() for t in inputs), float(near_plane), float(pixel_noise_th),
        float(max_rel_depth), float(alpha_thr), int(max_samples), int(seed),
        bool(use_device_subsample), None if world_poses is None else world_poses.contiguous())


def rasterize_gaussians(
    means3D,
    means2D,
    means2D_densify,
    sh,
    colors_precomp,
    normals_precomp,
    semantics_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    dirs,
    inside,
    raster_settings,
    sh_dc=None,
    sh_rest=None,
):
    if sh_dc is None:
        sh_dc = torch.Tensor([])
    if sh_rest is None:
        sh_rest = torch.Tensor([])
    if raster_settings.f_count == 0:
        if inside is None:
            inside = torch.empty(0, dtype=torch.bool, device=means3D.device)
        return _RasterizeGaussians.apply(
            means3D,
            means2D,
            means2D_densify,
            sh,
            colors_precomp,
            normals_precomp,
            semantics_precomp,
            opacities,
            scales,
            rotations,
            cov3Ds_precomp,
            dirs,
            inside,
            raster_settings,
            sh_dc,
            sh_rest,
        )
    elif raster_settings.f_count == 1:
        return _RasterizeGaussians.forward_count(
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
        )
    elif raster_settings.f_count == 2:
        return _RasterizeGaussians.forward_visi(
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
        )
    elif raster_settings.f_count == 3:
        return _RasterizeGaussians.forward_visi_acc(
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
        )


class _RasterizeGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        means2D_densify,
        sh,
        colors_precomp,
        normals_precomp,
        semantics_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        dirs,
        inside,
        raster_settings,
        sh_dc,
        sh_rest,
    ):

        # Restructure arguments the way that the C++ lib expects them
        args = (
            raster_settings.bg, 
            means3D,
            colors_precomp,
            # normals_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug
        )
        gaussians_count, important_score, num_rendered, outmap, radii, geomBuffer, binningBuffer, imgBuffer = None, None, None, None, None, None, None, None
        median_depth, median_valid = None, None
        # Invoke C++/CUDA rasterizer
        # TODO(Kevin): pass the count in, but the output include a count list 
        if raster_settings.f_count == 1:
            args = args + (raster_settings.f_count,)
            if raster_settings.debug:
                cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
                try:
                    
                    gaussians_count, important_score, num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = _C.count_gaussians(*args)
                except Exception as ex:
                    torch.save(cpu_args, "snapshot_fw.dump")
                    print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                    raise ex
            else:
                gaussians_count, important_score, num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = _C.count_gaussians(*args)
            
        elif raster_settings.f_count == 2:
            args = args + (raster_settings.f_count,)
            if raster_settings.debug:
                cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
                try:
                    
                    gaussians_count, num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = _C.visi_gaussians(*args)
                except Exception as ex:
                    torch.save(cpu_args, "snapshot_fw.dump")
                    print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                    raise ex
            else:
                gaussians_count, num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = _C.visi_gaussians(*args)
            
        elif raster_settings.f_count == 3:
            args = args + (raster_settings.f_count,)
            if raster_settings.debug:
                cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
                try:
                    
                    gaussians_count, num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = _C.visi_gaussians_acc(*args)
                except Exception as ex:
                    torch.save(cpu_args, "snapshot_fw.dump")
                    print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                    raise ex
            else:
                gaussians_count, num_rendered, radii, geomBuffer, binningBuffer, imgBuffer = _C.visi_gaussians_acc(*args)
        
        else:
            args = (
                raster_settings.bg,
                means3D,
                colors_precomp,
                normals_precomp,
                semantics_precomp,
                opacities,
                scales,
                rotations,
                raster_settings.scale_modifier,
                cov3Ds_precomp,
                raster_settings.viewmatrix,
                raster_settings.projmatrix,
                dirs,
                raster_settings.tanfovx,
                raster_settings.tanfovy,
                raster_settings.image_height,
                raster_settings.image_width,
                sh,
                raster_settings.sh_degree,
                raster_settings.campos,
                raster_settings.prefiltered,
                inside,
                raster_settings.debug,
                raster_settings.return_median_depth,
                raster_settings.kernel_size,
                raster_settings.use_analytic_normal,
                sh_dc,
                sh_rest,
                raster_settings.geo_only,
            )
            if raster_settings.debug:
                cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
                try:
                    num_rendered, outmap, radii, geomBuffer, binningBuffer, imgBuffer, median_depth, median_valid = _C.rasterize_gaussians(*args)
                except Exception as ex:
                    torch.save(cpu_args, "snapshot_fw.dump")
                    print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                    raise ex
            else:
                num_rendered, outmap, radii, geomBuffer, binningBuffer, imgBuffer, median_depth, median_valid = _C.rasterize_gaussians(*args)
        # Keep relevant tensors for backward
        ctx.raster_settings = raster_settings
        ctx.num_rendered = num_rendered
        depth, alpha = outmap[3:4], outmap[7:8]
        ctx.save_for_backward(colors_precomp, normals_precomp, semantics_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh, geomBuffer, binningBuffer, imgBuffer, alpha, depth, dirs, inside, median_valid, sh_dc, sh_rest)

        if raster_settings.f_count == 1:
            return gaussians_count, important_score, color, radii
        elif raster_settings.f_count == 2:
            return gaussians_count, important_score, color, radii
        if raster_settings.return_median_depth:
            # median_valid is a 0/1 mask, it carries no gradient.
            ctx.mark_non_differentiable(median_valid)
            return outmap, radii, median_depth, median_valid
        return outmap, radii

    @staticmethod
    def forward_count(
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
    ):
        assert(raster_settings.f_count == 1)
        # Restructure arguments the way that the C++ lib expects them
        args = (
            raster_settings.bg, 
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug,
            raster_settings.f_count
        )
        # gaussians_count, important_score, num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = None, None, None, None, None, None, None, None
        # Invoke C++/CUDA rasterizer
        # TODO(Kevin): pass the count in, but the output include a count list 
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                gaussians_count, important_score, num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = _C.count_gaussians(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            gaussians_count, important_score, num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = _C.count_gaussians(*args)
                   
        return gaussians_count, important_score, color, radii 

    @staticmethod
    def forward_visi(
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
    ):
        assert(raster_settings.f_count == 2)
        # Restructure arguments the way that the C++ lib expects them
        args = (
            raster_settings.bg, 
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug,
            raster_settings.f_count
        )
        # gaussians_count, important_score, num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = None, None, None, None, None, None, None, None
        # Invoke C++/CUDA rasterizer
        # TODO(Kevin): pass the count in, but the output include a count list 
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                gaussians_count, num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = _C.visi_gaussians(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            gaussians_count, important_score, num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = _C.visi_gaussians(*args)
            # gaussians_count, _, num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = _C.count_gaussians(*args)
        
        return gaussians_count, important_score, color, radii 

    @staticmethod
    def forward_visi_acc(
        means3D,
        means2D,
        sh,
        colors_precomp,
        opacities,
        scales,
        rotations,
        cov3Ds_precomp,
        raster_settings,
    ):
        assert(raster_settings.f_count == 3)
        # Restructure arguments the way that the C++ lib expects them
        args = (
            means3D,
            colors_precomp,
            opacities,
            scales,
            rotations,
            raster_settings.scale_modifier,
            cov3Ds_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            raster_settings.prefiltered,
            raster_settings.debug,
            raster_settings.f_count
        )
        # gaussians_count, important_score, num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = None, None, None, None, None, None, None, None
        # Invoke C++/CUDA rasterizer
        # TODO(Kevin): pass the count in, but the output include a count list 
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                gaussians_count, num_rendered, radii, geomBuffer, binningBuffer, imgBuffer = _C.visi_gaussians_acc(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            gaussians_count, num_rendered, radii, geomBuffer, binningBuffer, imgBuffer = _C.visi_gaussians_acc(*args)
            # gaussians_count, _, num_rendered, color, radii, geomBuffer, binningBuffer, imgBuffer = _C.count_gaussians(*args)
        
        return gaussians_count, radii 

    @staticmethod
    # def backward(ctx, grad_color, grad_radii, grad_depth, grad_depth_var, grad_median_depth, grad_normal, grad_semantics, grad_alpha):
    # def backward(ctx, grad_color, grad_radii, grad_depth, grad_normal, grad_semantics, grad_alpha):
    # forward returns (outmap, radii) or, when return_median_depth is set,
    # (outmap, radii, median_depth, median_valid) -- hence the *rest.
    def backward(ctx, grad_color, _, *rest):

        # Restore necessary values from context
        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings
        if raster_settings.geo_only:
            raise RuntimeError("geo_only=True is forward-only and does not support backward()")
        colors_precomp, normals_precomp, semantics_precomp, means3D, scales, rotations, cov3Ds_precomp, radii, sh, geomBuffer, binningBuffer, imgBuffer, alpha, depth, dirs, inside, median_valid, sh_dc, sh_rest = ctx.saved_tensors

        grad_median_depth = rest[0] if len(rest) > 0 else None
        if raster_settings.return_median_depth and grad_median_depth is not None:
            grad_median_depth = grad_median_depth.contiguous()
        else:
            # No upstream gradient for the median depth -> skip that path
            # entirely (the CUDA side keys off an empty tensor).
            grad_median_depth = torch.Tensor([])

        # Restructure args as C++ method expects them
        need_densify_grad = getattr(raster_settings, "need_densify_grad", True)
        args = (raster_settings.bg,
                means3D,
                radii,
                colors_precomp,
                normals_precomp,
                semantics_precomp,
                scales,
                rotations,
                raster_settings.scale_modifier,
                cov3Ds_precomp,
                raster_settings.viewmatrix,
                raster_settings.projmatrix,
                dirs,
                raster_settings.tanfovx,
                raster_settings.tanfovy,
                grad_color,
                sh,
                raster_settings.sh_degree,
                raster_settings.campos,
                geomBuffer,
                num_rendered,
                binningBuffer,
                imgBuffer,
                alpha,
                depth,
                inside,
                raster_settings.debug,
                median_valid,
                grad_median_depth,
                raster_settings.return_median_depth,
                raster_settings.median_depth_opacity_grad,
                raster_settings.median_depth_densify_grad,
                raster_settings.kernel_size,
                raster_settings.use_analytic_normal,
                sh_dc,
                sh_rest,
                need_densify_grad)

        # Compute gradients for relevant tensors by invoking backward method
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                grad_means2D, grad_means2D_densify, grad_colors_precomp, grad_normals_precomp, grad_semantics_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations, grad_sh_dc, grad_sh_rest = _C.rasterize_gaussians_backward(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
            grad_means2D, grad_means2D_densify, grad_colors_precomp, grad_normals_precomp, grad_semantics_precomp, grad_opacities, grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations, grad_sh_dc, grad_sh_rest = _C.rasterize_gaussians_backward(*args)

        grads = (
            grad_means3D,
            grad_means2D,
            grad_means2D_densify if need_densify_grad else None,
            grad_sh if grad_sh.numel() > 0 else None,
            grad_colors_precomp,
            grad_normals_precomp,
            grad_semantics_precomp, # .unsqueeze(1)
            grad_opacities,
            grad_scales,
            grad_rotations,
            grad_cov3Ds_precomp,
            None,
            None,
            None,
            grad_sh_dc if grad_sh_dc.numel() > 0 else None,
            grad_sh_rest if grad_sh_rest.numel() > 0 else None,
        )

        return grads


class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int 
    tanfovx : float
    tanfovy : float
    bg : torch.Tensor
    scale_modifier : float
    viewmatrix : torch.Tensor
    projmatrix : torch.Tensor
    sh_degree : int
    campos : torch.Tensor
    prefiltered : bool
    debug : bool
    f_count : int
    # --- GGGS (Stochastic Solids) continuous median depth ------------------
    # When True, GaussianRasterizer.forward additionally returns
    # (median_depth, median_valid), both float32 [1, H, W].  median_depth is in
    # camera-z units, matching the outmap[3:4] convention.
    return_median_depth : bool = False
    # When False (default), dL/d(median_depth) is NOT accumulated into
    # grad_opacities.  It never touches grad_means2D / grad_means2D_densify.
    median_depth_opacity_grad : bool = False
    # Mip-Splatting 2D low-pass dilation; 0.0 keeps the legacy +0.3 filter.
    kernel_size : float = 0.0
    # A/B switch for geometry-driven densification (GGGS's T4).  When False
    # (default), dL/d(median_depth) contributes EXACTLY 0.0 to grad_means2D /
    # grad_means2D_densify (CRITICAL INVARIANT #1).  When True, the
    # d(t_peak)/d(d.xy) branch is accumulated into both, including the abs
    # channel, matching GGGS's render_backward.cu.
    median_depth_densify_grad : bool = False
    # --- GGGS analytic ray-plane normal -----------------------------------
    # When False (default) the per-Gaussian normal that is alpha-blended into
    # outmap[4:7] is `normals_precomp` (supplied by Python), and the whole
    # rasterizer is bitwise identical to the pre-flag behaviour.
    #
    # When True that normal is instead derived ANALYTICALLY from the 3D
    # covariance ray plane (GGGS render_forward.cu:232-240), so outmap[4:7] is
    # consistent with the ray-plane depth by construction, and its gradient
    # flows to means3D / scales / rotations (or cov3D_precomp) instead of to
    # `normals_precomp`.  Frame: CAMERA space, unit length, camera facing -
    # exactly the frame and sign of outmap[4:7] today (see ray_plane.h).
    #
    # `normals_precomp` is still used for the ray-plane DEPTH (outmap[3:4]) and
    # therefore still receives a gradient; pass it as before.  If it is omitted
    # entirely, the analytic normal drives the depth too.
    use_analytic_normal : bool = False
    # Forward-only geometry-only fast path (skips SH/RGB/normal/semantic blending,
    # keeping exact depth/alpha/median_depth/median_valid for detached neighbor views).
    geo_only : bool = False
    # Disable after densification to omit the absolute screen-space gradient.
    # The signed gradient still propagates to means3D.
    need_densify_grad : bool = True

class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def markVisible(self, positions):
        # Mark visible points (based on frustum culling for camera) with a boolean
        with torch.no_grad():
            raster_settings = self.raster_settings
            visible = _C.mark_visible(
                positions,
                raster_settings.viewmatrix,
                raster_settings.projmatrix)

        return visible

    @torch.no_grad()
    def evaluate_transmittance(self, points3D, means3D, opacities,
                               scales=None, rotations=None, cov3Ds_precomp=None):
        """GGGS-compatible (transmittance, inside) point query.

        `kernel_size` is intentionally NOT exposed: the query path hardcodes 0.0
        so that T(unproject(median_depth)) == 0.5 (see INVARIANT #2).
        """
        scales, rotations, cov3D_precomp = _prepare_transmittance_inputs(
            points3D, scales, rotations, cov3Ds_precomp, self.raster_settings)
        _, transmittance, inside = _evaluate_transmittance_single_view_raw(
            points3D.contiguous(), means3D, opacities, scales, rotations,
            cov3D_precomp, self.raster_settings)
        return transmittance, inside

    def forward(self, means3D, means2D, means2D_densify, opacities, shs = None, colors_precomp = None, normals_precomp=None, semantics_precomp = None, scales = None, rotations = None, cov3D_precomp = None, dirs=None, inside=None, sh_dc=None, sh_rest=None):
        
        raster_settings = self.raster_settings

        if not raster_settings.geo_only:
            has_shs = shs is not None
            has_split_sh = sh_dc is not None
            has_colors = colors_precomp is not None
            if int(has_shs) + int(has_split_sh) + int(has_colors) != 1:
                raise Exception('Please provide exactly one of shs, (sh_dc, sh_rest), or colors_precomp!')
        
        if ((scales is None or rotations is None) and cov3D_precomp is None) or ((scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')
        
        if shs is None:
            shs = torch.Tensor([])
        if sh_dc is None:
            sh_dc = torch.Tensor([])
        if sh_rest is None:
            sh_rest = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])
        
        if normals_precomp is None:
            normals_precomp = torch.Tensor([])

        if semantics_precomp is None:
            semantics_precomp = torch.Tensor([])
            
        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])
        if dirs is None:
            dirs = torch.Tensor([])

        # Invoke C++/CUDA rasterization routine
        return rasterize_gaussians(
            means3D,
            means2D,
            means2D_densify,
            shs,
            colors_precomp,
            normals_precomp,
            semantics_precomp,
            opacities,
            scales,
            rotations,
            cov3D_precomp,
            dirs,
            inside,
            raster_settings,
            sh_dc=sh_dc,
            sh_rest=sh_rest,
        )
        
    #TODO(Kevin add counter version of forward)
    def forward_count(self, means3D, means2D, opacities, shs = None, colors_precomp = None, scales = None, rotations = None, cov3D_precomp = None):
        
        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')
        
        if ((scales is None or rotations is None) and cov3D_precomp is None) or ((scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')
        
        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])

        # Invoke C++/CUDA rasterization routine
        return rasterize_gaussians(
            means3D,
            means2D,
            shs,
            colors_precomp,
            opacities,
            scales, 
            rotations,
            cov3D_precomp,
            raster_settings, 
        ) 

    #TODO(Kevin add counter version of forward)
    def forward_visi(self, means3D, means2D, opacities, shs = None, colors_precomp = None, scales = None, rotations = None, cov3D_precomp = None):
        
        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')
        
        if ((scales is None or rotations is None) and cov3D_precomp is None) or ((scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')
        
        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])

        # Invoke C++/CUDA rasterization routine
        return rasterize_gaussians(
            means3D,
            means2D,
            shs,
            colors_precomp,
            opacities,
            scales, 
            rotations,
            cov3D_precomp,
            raster_settings, 
        ) 

    #TODO(Kevin add counter version of forward)
    def forward_visi_acc(self, means3D, means2D, opacities, shs = None, colors_precomp = None, scales = None, rotations = None, cov3D_precomp = None):
        
        raster_settings = self.raster_settings

        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')
        
        if ((scales is None or rotations is None) and cov3D_precomp is None) or ((scales is not None or rotations is not None) and cov3D_precomp is not None):
            raise Exception('Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!')
        
        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])

        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])

        # Invoke C++/CUDA rasterization routine
        return rasterize_gaussians(
            means3D,
            means2D,
            shs,
            colors_precomp,
            opacities,
            scales, 
            rotations,
            cov3D_precomp,
            raster_settings, 
        ) 
