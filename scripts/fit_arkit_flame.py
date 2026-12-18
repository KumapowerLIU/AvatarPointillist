"""Fit shared FLAME controls to ARKit surface motion, without changing FLAME.

Zero identity and zero global/neck pose are used during fitting. Apply the
returned controls once to each identity with the original 100 expression bases.
This is geometric retargeting, not a tracked FLAME sequence.
"""
import numpy as np
import torch


@torch.inference_mode(False)
@torch.no_grad()
def fit(flame, basis, weights):
    """Return float32 (expression, jaw, eyes) arrays and JSON-safe fit diagnostics."""
    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device="cpu").detach().clone()

    basis, weights = tensor(basis), tensor(weights)
    if (basis.shape != (52, 5023, 3) or weights.ndim != 2 or not len(weights)
            or weights.shape[1] != 52 or not basis.isfinite().all() or not weights.isfinite().all()):
        raise ValueError("Expected finite ARKit [52,5023,3] basis and [T,52] weights")
    if (flame.shapedirs.shape != (5143, 3, 400) or flame.parents.tolist() != [-1, 0, 1, 1, 1]
            or flame.v_template.device.type != "cpu"):
        raise ValueError("Expected the unmodified CPU FLAME 300+100 model with teeth")

    # Upper and lower teeth are absent from the ARKit surface target. They
    # follow FLAME's rigid joints at render time, never a second jawOpen delta.
    v0 = tensor(flame.v_template)
    expr_dirs = tensor(flame.shapedirs[:, :, 300:])
    reg = tensor(flame.J_regressor[2:])
    skin = tensor(flame.lbs_weights[:5023, 2:])
    rest_joints = reg @ v0
    joint_dirs = (reg @ expr_dirs.flatten(1)).reshape(9, 100)
    vertex_dirs = expr_dirs[:5023].reshape(-1, 100)
    masks = flame.mask.v
    groups = {
        "face": masks.face, "lips": masks.lips_tight, "eyelids": masks.eyelids,
        "lip_rim": torch.cat([masks.lip_inside_ring, masks.lip_outside_ring_upper,
                              masks.lip_outside_ring_lower]),
    }
    importance = torch.full((5023,), .25)
    for name, value in (("face", 1.), ("lips", 4.), ("eyelids", 5.), ("lip_rim", 10.)):
        importance[groups[name]] = value

    # Exact neutral Jacobian. A small rotation about each axis displaces a
    # vertex by axis x (vertex - joint), scaled by its skinning weight.
    axes = torch.eye(3)
    dr = torch.linalg.cross(axes[:, None, :], axes[None, :, :]).transpose(1, 2)
    rel = v0[:5023, None, :] - rest_joints
    joint_jac = torch.einsum("aco,vjo,vj->vcja", dr, rel, skin)
    design = torch.cat([vertex_dirs, joint_jac.reshape(-1, 9)], 1).double()
    # Ridge scales in metres per unit of expression or radian of rotation.
    prior = torch.tensor([.002] * 100 + [.01, .025, .025] + [.003, .003, .01] * 2).square()
    precision = design.T @ (importance.repeat_interleave(3)[:, None] * design) + prior.diag()
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(precision)).float()
    low = torch.tensor([0., -.1, -.1] + [-.6] * 6)
    high = torch.tensor([.5, .1, .1] + [.6] * 6)
    # Compensate the linear expression solution when a joint reaches a bound.
    compensate = torch.linalg.solve(precision[:100, :100], precision[:100, 100:]).float()

    def deform(x):
        e, pose = x[:, :100], x[:, 100:].reshape(-1, 3, 3)
        offset = (e @ vertex_dirs.T).reshape(-1, 5023, 3)
        joints = rest_joints + (e @ joint_dirs.T).reshape(-1, 3, 3)
        # With head/neck at rest, all three moving joints have the same
        # unrotated parent. This is the center deformation of animation_forward_new.
        rotation_delta = torch.matrix_exp(torch.einsum("bja,aco->bjco", pose, dr)) - axes
        v = v0[:5023] + offset
        for j in range(3):
            delta = (v - joints[:, j:j+1]) @ rotation_delta[:, j].transpose(1, 2)
            offset = offset + delta * skin[:, j:j+1]
        return offset

    solutions, errors = [], []
    for w in weights.split(64):
        target = (w @ basis.flatten(1)).reshape(-1, 5023, 3)
        x = torch.zeros(len(w), 109)
        best = x.clone()
        best_loss = torch.full((len(w),), torch.inf)
        # One linear fit and five refinements using the exact nonlinear loss
        # gradient and the shared neutral Gauss-Newton preconditioner.
        for _ in range(7):
            with torch.enable_grad():
                x.requires_grad_(True)
                residual = deform(x) - target
                loss = ((residual.square().sum(-1) * importance).sum(1) + (x.square() * prior).sum(1))
                grad, = torch.autograd.grad(.5 * loss.sum(), x)
            best = torch.where((loss < best_loss)[:, None], x, best)
            best_loss = torch.minimum(loss, best_loss)
            x = x - grad @ inverse
            clamped = x[:, 100:].clamp(low, high)
            x[:, :100] += (x[:, 100:] - clamped) @ compensate.T
            x[:, 100:] = clamped
        if not best.isfinite().all() or not best_loss.isfinite().all():
            raise ValueError("Non-finite FLAME fit")
        solutions.append(best)
        errors.append((deform(best) - target).norm(dim=-1) * 1000)

    x, err = torch.cat(solutions), torch.cat(errors)
    expr, jaw, eyes = x.split((100, 3, 6), dim=1)
    # Check the fast objective against the actual model at representative poses.
    ids = torch.tensor([0, jaw[:, 0].argmax().item(), eyes.norm(dim=1).argmax().item(), len(x)-1])
    z = torch.zeros(len(ids), 3)
    check = flame.animation_forward_new(
        v_cano=v0[:5023], shape=torch.zeros(len(ids), 300), expr=expr[ids], rotation=z,
        neck=z, jaw=jaw[ids], eyes=eyes[ids], translation=z, return_landmarks=False,
        my_shapedirs_up=flame.shapedirs[:5023], my_lbs_weights=flame.lbs_weights[:5023])
    diff = (check["animated"] - (v0[:5023] + deform(x[ids]))).abs().max().item()
    if not diff < 2e-6:
        raise ValueError(f"Template FLAME drive mismatch ({diff} m)")
    report = {
        "method": "ARKit surface retargeted to 100 FLAME expressions and three joint rotations",
        "domain": "zero identity template, 5023 non-tooth vertices, no global or neck pose",
        "frames": len(x), "native_check_max_abs_m": diff,
        "jaw_x_range_rad": [jaw[:, 0].min().item(), jaw[:, 0].max().item()],
        "jaw_x_at_peak_arkit_open_rad": jaw[weights[:, 24].argmax(), 0].item(),
        "peak_jaw_frame": int(jaw[:, 0].argmax()), "expr_max_abs": expr.abs().max().item(),
        "eyes_max_abs_rad": eyes.abs().max().item(), "errors_mm": {},
    }
    for name, ids in {"surface": slice(None), **groups}.items():
        region = err[:, ids]
        report["errors_mm"][name] = dict(mean=region.mean().item(), rmse=region.square().mean().sqrt().item(),
                                        p95=float(np.percentile(region.numpy(), 95)),
                                        max_frame_mean=region.mean(1).max().item())
    return expr.contiguous().numpy(), jaw.contiguous().numpy(), eyes.contiguous().numpy(), report
