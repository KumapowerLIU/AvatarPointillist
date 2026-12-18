"""Independent CPU replay of AvatarPointillist's direct-RGB Gaussian renderer.

Inputs are activated NumPy Gaussian attributes in world space, after animation:
  xyz[N,3], scaling[N,3], rotation[N,4] (wxyz), opacity[N] or [N,1],
  shs[N,3] or [N,1,3] (RGB, despite the name), processed c2w[4,4], intr[4,4].
Output: float32[height,width,3], white background. No neural models or GPU.

Use the full intrinsic matrix including the projected principal point.
Supply width and height explicitly for this camera.
Quaternion normalization and Gaussian activations must already have happened.
The NumPy and CPU expf arithmetic is not claimed bitwise identical to CUDA.

First nonempty render builds the adjacent C++ file with a local C++ compiler.
The small library stays in this diagnostic directory. CPU_RASTER_THREADS
overrides the default of at most eight CPU worker threads.
"""
from functools import lru_cache
import ctypes
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import numpy as np


def _array(value, shape, name):
    out = np.ascontiguousarray(value, dtype=np.float32)
    if out.shape != shape or not np.isfinite(out).all():
        raise ValueError(f'{name} must be finite and shaped {shape}; got {out.shape}')
    return out


def preprocess(xyz, scaling, rotation, opacity, shs, c2w, intr,
               height=802, width=549):
    """Compute original rasterizer input geometry on CPU; also useful for audits.

    Returns point-indexed means2d, conic_opacity, depth, radii, rectangles,
    covariance2d and colors; order contains only points that touch image tiles.
    radii=0 denotes preprocessing rejection, not an opacity-based rejection.
    """
    height, width = int(height), int(width)
    if height <= 0 or width <= 0:
        raise ValueError('height and width must be positive')
    xyz = np.ascontiguousarray(xyz, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('xyz must be finite [N,3]')
    n = len(xyz)
    scale = _array(scaling, (n, 3), 'scaling')
    if np.any(scale < 0):
        raise ValueError('scaling must already be activated and nonnegative')
    q = _array(rotation, (n, 4), 'rotation')
    opacity = np.asarray(opacity)
    if opacity.shape == (n, 1):
        opacity = opacity[:, 0]
    opacity = _array(opacity, (n,), 'opacity')
    colors = np.asarray(shs)
    if colors.shape == (n, 1, 3):
        colors = colors[:, 0]
    colors = _array(colors, (n, 3), 'shs/RGB')
    c2w = _array(c2w, (4, 4), 'c2w')
    intr = _array(intr, (4, 4), 'intr')
    if intr[0, 0] <= 0 or intr[1, 1] <= 0:
        raise ValueError('Focal lengths must be positive')
    w2c = np.linalg.inv(c2w).astype(np.float32)
    # Torch's source fov is float32; math.tan receives that half-angle as double.
    fov_x = np.float32(2) * np.arctan2(np.float32(width), np.float32(2) * intr[0, 0])
    fov_y = np.float32(2) * np.arctan2(np.float32(height), np.float32(2) * intr[1, 1])
    tan_x = math.tan(float(np.float32(fov_x * np.float32(.5))))
    tan_y = math.tan(float(np.float32(fov_y * np.float32(.5))))
    tan_x32, tan_y32 = np.float32(tan_x), np.float32(tan_y)
    fx = np.float32(width) / (np.float32(2) * tan_x32)
    fy = np.float32(height) / (np.float32(2) * tan_y32)
    projection = np.zeros((4, 4), dtype=np.float32)
    projection[0, 0] = 2 * float(intr[0, 0]) / width
    projection[1, 1] = 2 * float(intr[1, 1]) / height
    projection[0, 2] = (2 * float(intr[0, 2]) + 1 - width) / width
    projection[1, 2] = (2 * float(intr[1, 2]) + 1 - height) / height
    projection[2, 2], projection[2, 3] = 100 / (100 - .01), -100 * .01 / (100 - .01)
    projection[3, 2] = 1
    # CUDA sees contiguous transposes of these matrices. This is the equivalent
    # column-vector algebra, including multiplication before point projection.
    full_projection = projection @ w2c
    homogeneous = np.concatenate((xyz, np.ones((n, 1), np.float32)), axis=1)
    camera_points = homogeneous @ w2c.T
    depth = np.ascontiguousarray(camera_points[:, 2])
    ids = np.flatnonzero(depth > np.float32(.2))
    means = np.zeros((n, 2), np.float32)
    covariance = np.zeros((n, 3), np.float32)
    conic = np.zeros((n, 4), np.float32)
    radii = np.zeros(n, np.int32)
    rectangles = np.zeros((n, 4), np.int32)
    if len(ids):
        clip = homogeneous[ids] @ full_projection.T
        ndc = clip[:, :2] * (np.float32(1) / (clip[:, 3:4] + np.float32(1e-7)))
        means[ids] = ((ndc + np.float32(1)) * np.array([width, height], np.float32)
                      - np.float32(1)) * np.float32(.5)
        r, x, y, z = q[ids].T
        R = np.empty((len(ids), 3, 3), np.float32)
        R[:, 0, 0] = 1 - 2 * (y*y + z*z)
        R[:, 0, 1] = 2 * (x*y - r*z)
        R[:, 0, 2] = 2 * (x*z + r*y)
        R[:, 1, 0] = 2 * (x*y + r*z)
        R[:, 1, 1] = 1 - 2 * (x*x + z*z)
        R[:, 1, 2] = 2 * (y*z - r*x)
        R[:, 2, 0] = 2 * (x*z - r*y)
        R[:, 2, 1] = 2 * (y*z + r*x)
        R[:, 2, 2] = 1 - 2 * (x*x + y*y)
        # GLM's R literal is column-major (the transpose of R here): M=S R^T.
        M = scale[ids, :, None] * R.transpose(0, 2, 1)
        world_cov = M.transpose(0, 2, 1) @ M
        t = camera_points[ids, :3].copy()
        tx = np.clip(t[:, 0] / t[:, 2], -np.float32(1.3)*tan_x32, np.float32(1.3)*tan_x32) * t[:, 2]
        ty = np.clip(t[:, 1] / t[:, 2], -np.float32(1.3)*tan_y32, np.float32(1.3)*tan_y32) * t[:, 2]
        J = np.zeros((len(ids), 2, 3), np.float32)
        J[:, 0, 0], J[:, 1, 1] = fx / t[:, 2], fy / t[:, 2]
        J[:, 0, 2] = -(fx * tx) / (t[:, 2] * t[:, 2])
        J[:, 1, 2] = -(fy * ty) / (t[:, 2] * t[:, 2])
        camera_J = J @ w2c[:3, :3]
        cov = camera_J @ world_cov @ camera_J.transpose(0, 2, 1)
        a, b, c = cov[:, 0, 0] + np.float32(.3), cov[:, 0, 1], cov[:, 1, 1] + np.float32(.3)
        determinant = a*c - b*b
        keep = determinant != 0
        ids, a, b, c, determinant = ids[keep], a[keep], b[keep], c[keep], determinant[keep]
        covariance[ids] = np.column_stack((a, b, c))
        inverse_det = np.float32(1) / determinant
        conic[ids] = np.column_stack((c*inverse_det, -b*inverse_det, a*inverse_det, opacity[ids]))
        mid = np.float32(.5) * (a+c)
        delta = np.sqrt(np.maximum(np.float32(.1), mid*mid-determinant))
        radius = np.ceil(np.float32(3) * np.sqrt(np.maximum(mid+delta, mid-delta)))
        if not np.isfinite(radius).all() or np.any(radius >= 2**31):
            raise ValueError('Invalid/overflowed projected covariance radius')
        radius = radius.astype(np.int32)
        # Match C/CUDA truncation toward zero, not floor or pixelwise 3-sigma clipping.
        grid = np.array([(width+15)//16, (height+15)//16], np.int32)
        radius_f32 = radius[:, None].astype(np.float32)
        rect_min = np.clip(np.trunc((means[ids]-radius_f32) / np.float32(16)), 0, grid).astype(np.int32)
        rect_max = np.clip(np.trunc((means[ids]+radius_f32+np.float32(15)) / np.float32(16)), 0, grid).astype(np.int32)
        touched = np.all(rect_max > rect_min, axis=1)
        ids, radius = ids[touched], radius[touched]
        rectangles[ids] = np.concatenate((rect_min[touched], rect_max[touched]), axis=1)
        radii[ids] = radius
    order = ids[np.argsort(depth[ids], kind='stable')].astype(np.int32)
    return dict(means2d=means, conic_opacity=conic, colors=colors, depth=depth,
                radii=radii, rectangles=rectangles, covariance2d=covariance,
                order=np.ascontiguousarray(order), height=height, width=width)


@lru_cache(maxsize=2)
def _backend(fast=False):
    here = Path(__file__).resolve().parent
    source = here / ('cpu_raster_fast.cpp' if fast else 'cpu_raster_blend.cpp')
    flags = ['-O3', '-std=c++17', '-fno-fast-math', '-ffp-contract=off', '-pthread']
    key = hashlib.sha256(source.read_bytes() + repr(flags).encode() + platform.platform().encode()).hexdigest()[:16]
    library = here / ('cpu_raster_blend_' + key + ('.dylib' if sys.platform == 'darwin' else '.so'))
    if not library.exists():
        compiler = shutil.which(os.environ.get('CXX', 'c++')) or shutil.which('clang++')
        if compiler is None:
            raise RuntimeError('A local C++ compiler is required')
        temporary = library.with_name(library.name + f'.{os.getpid()}.tmp')
        link = ['-dynamiclib'] if sys.platform == 'darwin' else ['-shared', '-fPIC']
        try:
            subprocess.run([compiler, *flags, *link, str(source), '-o', str(temporary)], check=True)
            os.replace(temporary, library)
        finally:
            temporary.unlink(missing_ok=True)
    lib = ctypes.CDLL(str(library))
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    lib.blend_tiles.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               f32, f32, f32, i32, i32, ctypes.c_int, ctypes.c_int, f32]
    lib.blend_tiles.restype = ctypes.c_int
    return lib


def render(xyz, scaling, rotation, opacity, shs, c2w, intr, height=802, width=549, *, fast=False):
    """Return float32 RGB [height,width,3], using only CPU NumPy and C++."""
    p = preprocess(xyz, scaling, rotation, opacity, shs, c2w, intr, height, width)
    out = np.ones((p['height'], p['width'], 3), np.float32)
    if not len(p['order']):
        return out
    threads = max(1, int(os.environ.get('CPU_RASTER_THREADS', min(8, os.cpu_count() or 1))))
    code = _backend(fast).blend_tiles(len(p['depth']), p['height'], p['width'],
                                 p['means2d'], p['conic_opacity'], p['colors'],
                                 p['rectangles'], p['order'], len(p['order']), threads, out)
    if code:
        raise RuntimeError(f'CPU blend_tiles failed with status {code}')
    return out


def _self_test():
    import json
    import time
    start = time.perf_counter()
    cam = np.eye(4, dtype=np.float32)
    K = cam.copy(); K[0, 0] = K[1, 1] = 64; K[0, 2] = K[1, 2] = 32
    q = np.array([[1, 0, 0, 0]], np.float32)
    def image(xyz, scales, rgb, alpha, rotations=None, camera=cam):
        n = len(xyz)
        return render(np.asarray(xyz), np.asarray(scales),
                      np.repeat(q, n, 0) if rotations is None else rotations,
                      np.asarray(alpha), np.asarray(rgb), camera, K, 65, 65)
    checks = []
    blank = render(np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 4)),
                   np.empty((0,)), np.empty((0, 3)), cam, K, 65, 65)
    assert blank.dtype == np.float32 and np.all(blank == 1)
    checks.append('empty scene is white float32')
    one = image([[0, 0, 1]], [[.02]*3], [[1, 0, 0]], [.5])
    np.testing.assert_allclose(one[32, 32], [1, .5, .5], atol=2e-6)
    checks.append('centered red alpha .5 gives [1,.5,.5] on white')
    near = image([[0, 0, .2]], [[.02]*3], [[0, 0, 0]], [1])
    low = image([[0, 0, 1]], [[.02]*3], [[0, 0, 0]], [1/256])
    assert np.all(near == 1) and np.all(low == 1)
    checks.append('z<=.2 culling and alpha<1/255 rejection')
    xy = [[0, 0, 2], [0, 0, 1]]; scales = [[.04]*3, [.02]*3]
    colors = [[0, 0, 1], [1, 0, 0]]
    depth = image(xy, scales, colors, [.5, .5])
    np.testing.assert_allclose(depth[32, 32], [.75, .25, .5], atol=2e-6)
    np.testing.assert_array_equal(depth, image(xy[::-1], scales[::-1], colors[::-1], [.5, .5]))
    checks.append('front-to-back depth order and input permutation invariance')
    stopped = image([[0, 0, 1]]*4, [[.02]*3]*4, [[0, 0, 0]]*4, [.98]*4)
    np.testing.assert_allclose(stopped[32, 32], [.0004]*3, atol=1e-7)
    checks.append('early termination skips the triggering Gaussian')
    anisotropic = image([[0, 0, 1]], [[.05, .01, .01]], [[0, 0, 0]], [.8])
    rotated = image([[0, 0, 1]], [[.05, .01, .01]], [[0, 0, 0]], [.8],
                    rotations=np.array([[2**-.5, 0, 0, 2**-.5]], np.float32))
    np.testing.assert_allclose(rotated, anisotropic.transpose(1, 0, 2), atol=3e-6)
    checks.append('wxyz 90-degree rotation swaps ellipse axes')
    moved_cam = cam.copy(); moved_cam[:3, 3] = [.2, -.3, .1]
    moved = image([[.2, -.3, 1.1]], [[.02]*3], [[1, 0, 0]], [.5], camera=moved_cam)
    np.testing.assert_allclose(moved, one, atol=3e-6)
    checks.append('joint camera/point translation preserves image')
    print(json.dumps({'status': 'PASS', 'checks': checks,
                      'elapsed_seconds': time.perf_counter()-start,
                      'cuda_equivalence': 'Not measured; CPU arithmetic is not bitwise CUDA.'}, indent=2))


if __name__ == '__main__':
    _self_test()
