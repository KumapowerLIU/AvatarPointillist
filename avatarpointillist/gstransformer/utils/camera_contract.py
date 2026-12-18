"""Opt-in pixel-coordinate and presentation helpers; no model dependencies."""
import math
import os

import numpy as np


def fix_enabled(name):
    return os.environ.get(name, '0') == '1'


def checked_hw(value):
    if value is None or len(value) != 2:
        raise ValueError('Explicit render_hw=(height, width) is required')
    h, w = value
    if int(h) != h or int(w) != w or min(h, w) <= 0:
        raise ValueError(f'Invalid render_hw: {value}')
    return int(h), int(w)


def resolve_render_hw(intrinsic, render_hw=None):
    if fix_enabled('AP_CAMERA_FIX'):
        return checked_hw(render_hw)
    return int(intrinsic[1, 2] * 2), int(intrinsic[0, 2] * 2)


def pinhole_projection(fx, fy, cx, cy, height, width, znear, zfar):
    """Column-vector projection matching DGR's ((ndc+1)*size-1)/2.

    Camera coordinates use positive z and image x/y directions. Thus projecting
    (x,y,z) gives exactly (fx*x/z+cx, fy*y/z+cy), including off-centre intrinsics.
    """
    h, w = checked_hw((height, width))
    if not all(math.isfinite(float(v)) for v in (fx, fy, cx, cy, znear, zfar)):
        raise ValueError('Non-finite camera parameter')
    if min(fx, fy, znear) <= 0 or zfar <= znear:
        raise ValueError('Invalid focal length or clipping planes')
    p = np.zeros((4, 4), dtype=np.float32)
    p[0, 0], p[1, 1] = 2 * fx / w, 2 * fy / h
    p[0, 2], p[1, 2] = (2 * cx + 1 - w) / w, (2 * cy + 1 - h) / h
    p[2, 2], p[2, 3] = zfar / (zfar - znear), -zfar * znear / (zfar - znear)
    p[3, 2] = 1
    return p


def inclusive_crop_bounds(mask, aspect_standard, enlarge_ratio):
    """Keep the inclusive foreground extrema inside exclusive slice bounds."""
    if mask.ndim > 2:
        mask = mask[..., 0]
    ys, xs = np.where(mask > 0)
    if not len(xs):
        raise ValueError('empty mask')
    h, w = mask.shape
    cx, cy = w / 2, h / 2
    hw = max(cx - xs.min(), xs.max() + 1 - cx)
    hh = max(cy - ys.min(), ys.max() + 1 - cy)
    if hh / hw >= aspect_standard:
        hw = hh / aspect_standard
    else:
        hh = hw * aspect_standard
    # pad_to_square precedes this helper in both image loaders. Clamping also
    # makes the bounds valid for standalone rectangular images.
    if any(abs(float(r) - 1) > .01 for r in enlarge_ratio):
        limit = min(cy / hh, cx / hw)
        low, high = (min(limit, float(r)) for r in enlarge_ratio)
        factor = low + np.random.rand() * (high - low)
        hw, hh = hw * factor, hh * factor
    return (max(0, math.floor(cx - hw)), max(0, math.floor(cy - hh)),
            min(w, math.ceil(cx + hw)), min(h, math.ceil(cy + hh)))


def fit_image_to_canvas(image, height, width, resize, background=255):
    """Letterbox an HWC image; resize is a callable(image, (width, height))."""
    h, w = checked_hw((height, width))
    ih, iw = image.shape[:2]
    ratio = min(h / ih, w / iw)
    rh, rw = max(1, min(h, round(ih * ratio))), max(1, min(w, round(iw * ratio)))
    resized = resize(image, (rw, rh))
    canvas = np.full((h, w, image.shape[2]), background, dtype=image.dtype)
    y, x = (h - rh) // 2, (w - rw) // 2
    canvas[y:y + rh, x:x + rw] = resized
    return canvas
