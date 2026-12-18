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

import torch
import math
from typing import Union
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene import GaussianModel, FlameGaussianModel
from utils.sh_utils import eval_sh


def render(viewpoint_camera, pc: Union[GaussianModel ], pipe,
           bg_color: torch.Tensor, scaling_modifier=1.0, override_color=None, use_rgb=True, use_triplane=False):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform.cuda(),
        projmatrix=viewpoint_camera.full_proj_transform.cuda(),
        sh_degree=0 if use_rgb else pc.active_sh_degree,
        campos=viewpoint_camera.camera_center.cuda(),
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    cov3D_precomp = None
    shs = None

    if use_triplane:
        opcity_triplane = pc.get_opacity_triplane
        scales_triplane = pc.get_scaling_triplane
        rotations_triplane = pc.get_rotation_triplane
        if use_rgb:

            colors_precomp_triplane  = pc.get_features(viewpoint_camera.camera_center)
        else:
            colors_precomp_triplane = None
            shs = pc.get_features(viewpoint_camera.camera_center)
        # print('colors_precomp_triplane', colors_precomp_triplane.shape)
        rendered_image_triplane, radii_triplane = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp_triplane,
            opacities=opcity_triplane ,
            scales=scales_triplane  ,
            rotations=rotations_triplane ,
            cov3D_precomp=cov3D_precomp)
        return {"render": rendered_image_triplane,
                "viewspace_points": screenspace_points,
                "visibility_filter": radii_triplane > 0,
                "radii": radii_triplane}



    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.

    shs = None
    colors_precomp = None
    if override_color is None and use_rgb is False:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features(viewpoint_camera.camera_center)
    else:
        if override_color is not None:
            colors_precomp = override_color
        elif use_rgb:
            colors_precomp = pc.get_rgbs

        # rendered_image_triplane, radii_triplane = rasterizer(
        #     means3D=means3D,
        #     means2D=means2D,
        #     shs=shs,
        #     colors_precomp=colors_precomp_triplane,
        #     opacities=opacity ,
        #     scales=scales ,
        #     rotations=rotations,
        #     cov3D_precomp=cov3D_precomp)

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    # The bundled extension returns two tensors. Other builds append depth and alpha.
    rendered_image, radii, *_ = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp)

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.


    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter": radii > 0,
            "radii": radii}
