"""Fit a procedural pair of dental arches once per avatar, before FLAME skinning.

Decoder positions and scales are in metres. The crown design and fitting rules
use millimetres. No changes are made to the decoder state or its saved outputs.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Fit:
    edge: float
    depth: float
    lower: float
    width: float
    center: float
    brightness: float
    bottom_gain: float


def _estimate(gs, upper, lower, rim):
    """Use the central FLAME incisor edge for height and visible enamel for depth."""
    if rim.shape != (15, 3) or not np.isfinite(rim).all():
        return None, 'Missing FLAME incisor edge'
    cx, cy, cz = rim[6:9].mean(0)
    span = np.ptp(rim[:, 0])
    if not (32 < span < 65 and abs(cx) < 10 and -80 < cy < -20 and 5 < cz < 90):
        return None, 'Unsupported FLAME dental geometry'
    x, y, z = gs['xyz'].T * 1000
    rgb = gs['shs'][:, 0]
    value = rgb.mean(1)
    near = ((abs(x - cx) < 12) & (abs(y - cy) < 12) & (abs(z - cz) < 14)
            & (gs['opacity'][:, 0] > .15) & (value > .50) & (rgb[:, 0] - rgb[:, 2] < .25))
    front = upper & near
    if front.sum() < 6 or not lower.any():
        return None, 'Insufficient tooth bindings or visible upper enamel'
    depth = np.median(z[front])
    if abs(depth - cz) > 10 or np.median(abs(z[front] - depth)) > 4:
        return None, 'Uncertain tooth depth'
    width = float(np.clip(span / 50, .86, 1.08))
    edge = cy - 3.5 * width + .2 * np.clip(np.median(y[front]) - cy, -4, 4)
    light = np.clip(np.percentile(value[front], 75) + .20, .80, .96)
    gain = np.clip(np.median(value[lower & near]) / .71, .78, .96) if (lower & near).sum() >= 6 else .88
    return Fit(edge, depth + .35, edge + 7.2 * width, width, cx * .5, light, gain), None


def _arch(fit, upper):
    """Sample ten rounded crowns. The back teeth fade into the mouth interior."""
    widths = (8.2, 6.5, 6.1, 5.5, 5.) if upper else (5.3, 5.6, 5.9, 5.25, 5.)
    heights = (9., 8.4, 9., 8., 7.5) if upper else (7., 7., 7.4, 7., 6.7)
    edges = (0., .75, .12, .68, 1.) if upper else (0., -.12, -.48, -.68, -1.)
    radius = 23.8 * fit.width
    points = []
    for side in (-1, 1):
        offset = 0.
        for tooth, (width, height, edge) in enumerate(zip(widths, heights, edges)):
            width *= fit.width
            u, v = np.meshgrid(np.linspace(-1., 1., max(round(width / .52), 6)),
                               np.linspace(0., 1., round(height / .54)))
            u, v = u.ravel(), v.ravel()
            incisal = (.38 if tooth < 2 else .65) * u**4 + (.35 * u**2 if tooth == 2 else 0.)
            arc = offset + width / 2 + u * (width - .70) * .5 * (1 - .13 * v**3 - .052 * (1 - v)**9)
            x = side * radius * np.sin(arc / radius) + fit.center
            rise = (edge + incisal + v * (height - incisal)
                    + .14 * side * (1 - v) * np.sin(tooth + 1) + .16 * u * np.cos(side * tooth + .3))
            y = fit.edge + rise if upper else fit.lower - rise
            z = fit.depth - radius * (1 - np.cos(arc / radius)) - (0. if upper else 4.2)
            z -= .70 * u**2 + .31 * u**6 + 2.4 * (v - .38)**2
            shade = 1 - .07 * u**2 - .135 * u**6 - .36 * v**2 - .092 * (1 - v)**8
            shade *= np.clip(1.01 - .69 * (arc / 25)**1.87, .33, 1.)
            shade *= fit.brightness * (1. if upper else .75 * fit.bottom_gain)
            shade *= 1. + .015 * np.sin((side + 3) * 2.5 + tooth)
            shade *= 1. + .03 * np.sin(2. * u + 3. * v + side * arc * .5)
            color = shade[:, None] * np.array([.897, .852, .770])
            color += np.exp(-((u + .33) / .35)**2 - ((v - .40) / .23)**2)[:, None] * .034
            points.append(np.column_stack([x, y, z, color, .88 * np.clip((25 - arc) / 6., 0., 1.)]))
            offset += width
    pts = np.vstack(points).astype(np.float32)
    return pts[:, :3] * .001, pts[:, 3:6], pts[:, 6:7]


def _trim(gs, anchors, scales):
    """Shorten thin vertical mouth streaks once in a fixed frontal projection."""
    from scripts.cpu_raster import preprocess

    if not anchors.any():
        return
    c = np.diag([1., -1., -1., 1.])
    c[:3, 3] = [0., .012, 1.14]
    k = np.eye(4)
    k[0, 0] = k[1, 1] = 2049.18
    k[0, 2] = k[1, 2] = 319.5
    p = preprocess(gs['xyz'], gs['scaling'], gs['rotation'], gs['opacity'], gs['shs'], c, k, 640, 640)
    x, y = p['means2d'].T
    u, v, w = p['covariance2d'].T
    d = np.hypot((u - w) / 2, v)
    big = np.sqrt(np.maximum(0, (u + w) / 2 + d))
    small = np.sqrt(np.maximum(0, (u + w) / 2 - d))
    cx, cy = np.median(p['means2d'][anchors], axis=0)
    depth = np.median(p['depth'][anchors])
    local = (abs(x - cx) < 39) & (abs(y - cy - 7.) < 21) & (abs(p['depth'] - depth) < .018)
    ids = np.flatnonzero(local & (big > 2.2) & (small < .94) & (w > u * 1.65) & (gs['opacity'][:, 0] > .045))
    axes = np.argmax(scales[ids], axis=1)
    scales[ids, axes] *= np.clip(1.22 / big[ids], .14, 1.)


def fit_gaussians(gs, upper, lower, rim):
    """Return a render copy, the number of upper splats to add, and a receipt."""
    fit, reason = _estimate(gs, upper, lower, rim)
    if fit is None:
        return gs, 0, dict(gaussians=len(gs['xyz']), dental_refinement='skipped', dental_reason=reason)
    top, bottom = _arch(fit, True), _arch(fit, False)
    extra = len(top[0]) + len(bottom[0])
    x, y, z = gs['xyz'].T * 1000
    local = ((abs(x - fit.center) < 27) & (y > fit.edge - 13) & (y < fit.edge + 18)
             & (z > fit.depth - 22) & (z < fit.depth + 4.))
    rgb = gs['shs'][:, 0]
    # Some skin and mouth interior splats share tooth bindings. Keep their opacity.
    enamel = local & (upper | lower) & (rgb.mean(1) > .425) & (rgb[:, 0] - rgb[:, 2] < .31)
    alpha = gs['opacity'].copy()
    alpha[enamel] *= .035
    scales = gs['scaling'].copy()
    _trim(gs, upper & enamel, scales)
    result = dict(
        xyz=np.vstack((gs['xyz'], top[0], bottom[0])),
        shs=np.vstack((gs['shs'], top[1][:, None], bottom[1][:, None])),
        scaling=np.vstack((scales, np.full((extra, 3), .365e-3, np.float32))),
        rotation=np.vstack((gs['rotation'], np.tile(np.array([1, 0, 0, 0], np.float32), (extra, 1)))),
        opacity=np.vstack((alpha, top[2], bottom[2])))
    if gs.get('offset') is not None:
        result['offset'] = np.vstack((gs['offset'], np.zeros((extra, 3), np.float32)))
    return result, len(top[0]), dict(gaussians=len(result['xyz']), dental_refinement='auto')


def refine(head, shape, bind, gs, lbs, dirs):
    """Attach upper and lower splats to the neck and jaw with rigid FLAME weights."""
    import torch

    faces = head.faces[bind.reshape(-1).long()]
    masks = []
    for side in ('upper', 'lower'):
        ids = head.mask.get_vid_by_region('teeth_' + side, keep_order=True).reshape(-1).to(faces.device)
        masks.append(torch.isin(faces, ids).all(1).cpu().numpy())
        if side == 'upper':
            edge = ids[15:30]
    # Compute the neutral rim from the same identity as the decoder.
    rim = head.v_template[edge].float() + head.shapedirs[edge, :, :300].float() @ shape.reshape(300).float()
    result, top, receipt = fit_gaussians(gs, *masks, rim.detach().cpu().numpy() * 1000)
    if not top:
        return gs, lbs, dirs, receipt
    extra = len(result['xyz']) - len(gs['xyz'])
    weights = lbs.new_zeros(extra, 5)
    weights[:top, 1] = 1
    weights[top:, 2] = 1
    return (result, torch.cat((lbs, weights)),
            torch.cat((dirs, dirs.new_zeros(extra, *dirs.shape[1:]))), receipt)


def refine_model(head, shape, bind, model, lbs, dirs):
    """Adapter for the multiview renderer. The source model remains canonical."""
    fields = ('xyz', 'opacity', 'scaling', 'rotation', 'shs', 'offset')
    gs = {k: getattr(model, k).detach().float().cpu().numpy()
          for k in fields if getattr(model, k, None) is not None}
    result, lbs, dirs, receipt = refine(head, shape, bind, gs, lbs, dirs)
    if result is gs:
        return model, lbs, dirs, receipt
    import torch
    attrs = {k: torch.from_numpy(v).to(getattr(model, k)) for k, v in result.items()}
    return type(model)(**attrs), lbs, dirs, receipt
