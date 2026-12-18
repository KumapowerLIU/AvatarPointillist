"""Opt-in geometry fixes. Defaults preserve the released inference behavior."""
import os
import torch


def env_enabled(name):
    return os.environ.get(name, "0") == "1"


def stable_barycentric(points, triangles):
    """Closest-triangle barycentrics, including collinear/coincident triangles.

    Work in float64 so tiny FLAME triangles do not require a fixed area floor.
    Outside projections use the closest edge; weights stay in the simplex.
    """
    dtype = points.dtype
    p, tri = points.double(), triangles.double()
    if not bool(torch.isfinite(p).all() and torch.isfinite(tri).all()):
        raise ValueError("Non-finite point or FLAME triangle")
    a, b, c = tri.unbind(-2)
    u, v, w = b-a, c-a, p-a
    uu, uv, vv = (u*u).sum(-1), (u*v).sum(-1), (v*v).sum(-1)
    wu, wv = (w*u).sum(-1), (w*v).sum(-1)
    det = uu*vv-uv.square()
    valid = det > 16*torch.finfo(torch.float64).eps*(uu*vv)
    divisor = torch.where(valid, det, torch.ones_like(det))
    wb, wc = (vv*wu-uv*wv)/divisor, (uu*wv-uv*wu)/divisor
    projected = torch.stack((1-wb-wc, wb, wc), -1)
    inside = valid & (projected >= 0).all(-1)
    candidates, distances = [], []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        edge = tri[..., j, :] - tri[..., i, :]
        edge2 = edge.square().sum(-1)
        t = ((p-tri[..., i, :])*edge).sum(-1)/edge2.clamp_min(torch.finfo(torch.float64).tiny)
        t = t.clamp(0, 1)
        weights = torch.zeros_like(projected)
        weights[..., i], weights[..., j] = 1-t, t
        candidates.append(weights)
        closest = tri[..., i, :] + t[..., None]*edge
        distances.append((p-closest).square().sum(-1))
    choice = torch.stack(distances, -1).argmin(-1)
    candidates = torch.stack(candidates, -2)
    edge_weights = candidates.gather(-2, choice[..., None, None].expand(*choice.shape, 1, 3)).squeeze(-2)
    weights = torch.where(inside[..., None], projected, edge_weights)
    weights = weights.clamp(0, 1)
    return (weights/weights.sum(-1, keepdim=True)).to(dtype)


def interpolation_barycentric(points, v0, v1, v2):
    if env_enabled("AP_STABLE_INTERP"):
        return stable_barycentric(points, torch.stack((v0, v1, v2), -2))
    # Keep the released arithmetic (including its absolute denominator floor).
    u, v, w = v1-v0, v2-v0, points-v0
    uu = torch.einsum('ni,ni->n', u, u)
    uv = torch.einsum('ni,ni->n', u, v)
    vv = torch.einsum('ni,ni->n', v, v)
    wu = torch.einsum('ni,ni->n', w, u)
    wv = torch.einsum('ni,ni->n', w, v)
    denom = uu*vv-uv*uv
    denom[denom.abs() < 1e-6] = 1e-6
    b1, b2 = (vv*wu-uv*wv)/denom, (uu*wv-uv*wu)/denom
    return torch.stack((1.0-b1-b2, b1, b2), 1)


def proper_polar_rotation(linear):
    """Closest proper rotation; zero/rank-deficient transforms use identity."""
    if not bool(torch.isfinite(linear).all()):
        raise ValueError("Non-finite LBS transform")
    work = linear.double()
    u, s, vh = torch.linalg.svd(work)
    sign = torch.where(torch.linalg.det(u@vh) < 0, -torch.ones_like(s[..., 0]), torch.ones_like(s[..., 0]))
    correction = torch.ones_like(s)
    correction[..., -1] = sign
    rotation = (u*correction[..., None, :])@vh
    valid = s[..., -1] > 32*torch.finfo(torch.float64).eps*s[..., 0]
    eye = torch.eye(3, dtype=work.dtype, device=work.device).expand_as(work)
    return torch.where(valid[..., None, None], rotation, eye).to(linear.dtype)


def lbs_polar_rotation(transforms, weights):
    """transforms [B,J,4,4], weights [N,J] -> rotations [B,N,3,3]."""
    linear = torch.einsum('nj,bjkl->bnkl', weights, transforms[..., :3, :3])
    return proper_polar_rotation(linear)


def matrix_to_quaternion_wxyz(matrix):
    """Stable largest-component conversion, including half-turn rotations."""
    m00,m01,m02 = matrix[...,0,:].unbind(-1)
    m10,m11,m12 = matrix[...,1,:].unbind(-1)
    m20,m21,m22 = matrix[...,2,:].unbind(-1)
    magnitudes = torch.stack((1+m00+m11+m22, 1+m00-m11-m22,
                              1-m00+m11-m22, 1-m00-m11+m22), -1).clamp_min(0).sqrt()
    candidates = torch.stack((
        torch.stack((magnitudes[...,0].square(),m21-m12,m02-m20,m10-m01),-1),
        torch.stack((m21-m12,magnitudes[...,1].square(),m10+m01,m02+m20),-1),
        torch.stack((m02-m20,m10+m01,magnitudes[...,2].square(),m12+m21),-1),
        torch.stack((m10-m01,m20+m02,m21+m12,magnitudes[...,3].square()),-1)), -2)
    candidates = candidates/(2*magnitudes.clamp_min(.1)[..., :, None])
    index = magnitudes.argmax(-1)
    return candidates.gather(-2,index[...,None,None].expand(*index.shape,1,4)).squeeze(-2)


def rotate_gaussian_quaternions(rotation_wxyz, lbs_rotation):
    """Apply the world-space LBS rotation on the left of Gaussian wxyz."""
    left = matrix_to_quaternion_wxyz(lbs_rotation)
    left, right = torch.broadcast_tensors(left, rotation_wxyz)
    aw,ax,ay,az = left.unbind(-1)
    bw,bx,by,bz = right.unbind(-1)
    q = torch.stack((aw*bw-ax*bx-ay*by-az*bz,
                     aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx,
                     aw*bz+ax*by-ay*bx+az*bw), -1)
    norm = q.norm(dim=-1,keepdim=True)
    identity = torch.zeros_like(q); identity[...,0] = 1
    return torch.where(norm > 1e-12, q/norm.clamp_min(1e-12), identity)
