"""Extract an optional jaw basis from a fitted subject's validation and test frames."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def farthest_point_sampling(points):
    """
    :param points: torch.Tensor, (N, D), D is the dimension of each point
    :return: (N, )
    """
    rest_indices = list(range(points.shape[0]))
    sampled_indices = [0]
    rest_indices.remove(sampled_indices[0])
    while len(rest_indices) > 0:
        rest_points = points[rest_indices]
        sampled_points = points[sampled_indices]
        dot_dist = torch.abs(torch.einsum('vi,mi->vm', rest_points, sampled_points))  # larger is closer
        neg_dot_dist = 1. - dot_dist  # smaller is closer
        min_dist = neg_dot_dist.min(1)[0]
        argmax_pos = min_dist.argmax().item()
        max_idx = rest_indices[argmax_pos]
        sampled_indices.append(max_idx)
        del rest_indices[argmax_pos]
    return sampled_indices

def axis_angle_to_quaternion(axis_angle: torch.Tensor) -> torch.Tensor:
    #copy from pytorch3d.transforms
    """
    Convert rotations given as axis/angle to quaternions.

    Args:
        axis_angle: Rotations given as a vector in axis angle form,
            as a tensor of shape (..., 3), where the magnitude is
            the angle turned anticlockwise in radians around the
            vector's direction.

    Returns:
        quaternions with real part first, as tensor of shape (..., 4).
    """
    angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    half_angles = angles * 0.5
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = (
        torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    )
    # for x small, sin(x/2) is about x/2 - (x/2)^3/6
    # so sin(x/2)/x is about 1/2 - (x*x)/48
    sin_half_angles_over_angles[small_angles] = (
        0.5 - (angles[small_angles] * angles[small_angles]) / 48
    )
    quaternions = torch.cat(
        [torch.cos(half_angles), axis_angle * sin_half_angles_over_angles], dim=-1
    )
    return quaternions

def quaternion_to_axis_angle(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as quaternions to axis/angle.

    Args:
        quaternions: quaternions with real part first,
            as tensor of shape (..., 4).

    Returns:
        Rotations given as a vector in axis angle form, as a tensor
            of shape (..., 3), where the magnitude is the angle
            turned anticlockwise in radians around the vector's
            direction.
    """
    norms = torch.norm(quaternions[..., 1:], p=2, dim=-1, keepdim=True)
    half_angles = torch.atan2(norms, quaternions[..., :1])
    angles = 2 * half_angles
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = (
        torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    )
    # for x small, sin(x/2) is about x/2 - (x/2)^3/6
    # so sin(x/2)/x is about 1/2 - (x*x)/48
    sin_half_angles_over_angles[small_angles] = (
        0.5 - (angles[small_angles] * angles[small_angles]) / 48
    )
    return quaternions[..., 1:] / sin_half_angles_over_angles

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("union", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    poses = [torch.FloatTensor([0, 0, 0, 1.0])]
    for split, interval in (("val", 1), ("test", 16)):
        frames = json.loads((args.union / f"transforms_{split}.json").read_text())["frames"]
        for frame in frames[::interval]:
            with np.load(args.union / frame["flame_param_path"]) as params:
                pose = torch.FloatTensor(params["jaw_pose"])
                poses.append(axis_angle_to_quaternion(pose).flatten())
    if len(poses) < 2:
        parser.error("No jaw poses in the selected splits")
    poses = torch.stack(poses)
    ordered = poses[farthest_point_sampling(poses)]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as out:
        np.savez(out, jaw_poses=ordered.numpy())
