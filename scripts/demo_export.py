"""Export a completed, trusted local inference run for viewing and FLAME replay."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image

from scripts.inference_support import STEM, decoder_source, sha

ROOT = Path(__file__).resolve().parents[1]
EXPORTS = ('flame_mesh.obj', 'point_cloud.ply', 'gaussian_avatar.ply',
           'rotation.mp4', 'animation.mp4', 'preview.png')
SH0 = 0.28209479177387814
SIZE = 640
FPS = 30


def _read(path):
    return json.loads(path.read_text())


def _ply(path, columns, values):
    """Write float attributes in vertex order. XYZ matches the AR binary PLY."""
    if values.shape != (len(values), len(columns)) or not np.isfinite(values).all():
        raise ValueError(f'Invalid data for {path.name}')
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(values)}',
              *(f'property float {key}' for key in columns), 'end_header', '']
    with path.open('xb') as stream:
        stream.write('\n'.join(header).encode('ascii'))
        np.asarray(values, dtype='<f4').tofile(stream)


def _validate_gaussians(gs, n):
    for k, width in dict(xyz=3, offset=3, scaling=3, rotation=4, opacity=1).items():
        if gs[k].shape != (n, width) or not np.isfinite(gs[k]).all():
            raise ValueError(f'Unexpected Gaussian attribute {k}')
    rgb, alpha, scales = gs['shs'], gs['opacity'], gs['scaling']
    if (rgb.shape != (n, 1, 3) or not np.isfinite(rgb).all() or scales.min() <= 0 or
            alpha.min() < 0 or alpha.max() > 1 or
            not np.allclose(np.linalg.norm(gs['rotation'], axis=1), 1, rtol=0, atol=1e-5)):
        raise ValueError('Invalid canonical Gaussian attributes')


def _validate_source(points, gs):
    if not len(points) or points.shape != (len(points), 3):
        raise ValueError('Expected an ordered AR point cloud')
    _validate_gaussians(gs, len(points))
    # The decoder stores absolute centers and offsets. Never apply the offset twice.
    if not np.allclose(points + gs['offset'], gs['xyz'], rtol=0, atol=2e-7):
        raise ValueError('Decoder centers do not match these AR points')


def _export_geometry(dest, points, gs, refined=None):
    _validate_source(points, gs)
    if refined is not None:
        _validate_gaussians(refined, len(refined['xyz']))
        if not np.array_equal(refined['xyz'][:len(points)], gs['xyz']):
            raise ValueError('Refinement changed the original Gaussian centers')
        gs = refined
    rgb, alpha, scales = gs['shs'], gs['opacity'], gs['scaling']
    # AvatarPointillist stores activated direct RGB. Standard degree-zero 3DGS
    # readers expect SH DC, opacity logits, log-scales and wxyz quaternions.
    dc = (rgb[:, 0] - 0.5) / SH0
    alpha = np.clip(alpha.astype(np.float64), 1e-12, 1. - 1e-12)
    logits = np.log(alpha) - np.log1p(-alpha)
    columns = 'x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'.split()
    values = np.column_stack((gs['xyz'], np.zeros_like(gs['xyz']), dc, logits, np.log(scales), gs['rotation']))
    _ply(dest / 'point_cloud.ply', ('x', 'y', 'z'), points)
    _ply(dest / 'gaussian_avatar.ply', columns, values)


def _orbit_camera(phase):
    """A periodic front -> side -> opposite side -> front arc around the head."""
    yaw = np.deg2rad(60.) * np.sin(2 * np.pi * phase)
    c, s = np.cos(yaw), np.sin(yaw)
    c2w = np.eye(4, dtype=np.float32)
    # World +Y is up. The rasterizer uses camera +Y down, +Z forward.
    c2w[:3, :3] = [[c, 0, -s], [0, -1, 0], [-s, 0, -c]]
    c2w[:3, 3] = np.array([0., -.01, -.04]) - 1.17 * c2w[:3, 2]
    intr = np.eye(4, dtype=np.float32)
    intr[0, 0] = intr[1, 1] = 2049.18
    intr[0, 2] = intr[1, 2] = (SIZE - 1) / 2.
    return c2w, intr


def _orbit(dest, gs, progress, length=6 * FPS):
    from scripts.cpu_raster import render

    path = dest / 'rotation.mp4'
    stream = ff.write_frames(str(path), (SIZE, SIZE), fps=FPS, codec='libx264', pix_fmt_out='yuv420p',
                             macro_block_size=1, quality=None, output_params=[
                                 '-threads', '2', '-crf', '15', '-preset', 'fast', '-movflags', '+faststart'])
    stream.send(None)
    try:
        for i in range(length):
            rgb = render(gs['xyz'], gs['scaling'], gs['rotation'], gs['opacity'], gs['shs'],
                         *_orbit_camera(i / length), SIZE, SIZE, fast=True)
            if not np.isfinite(rgb).all() or rgb.min() >= 1:
                raise ValueError(f'Empty or non-finite orbit frame {i}')
            frame = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            if i == 0:
                Image.fromarray(frame).save(dest / 'preview.png')
            stream.send(np.ascontiguousarray(frame))
            if i % 10 == 0:
                progress(.75 + .25 * i / length, 'Rendering the camera orbit')
    finally:
        stream.close()
    reader = ff.read_frames(str(path))
    meta = next(reader)
    if (sum(1 for _ in reader) != length or tuple(meta['size']) != (SIZE, SIZE)
            or meta['fps'] != FPS):
        raise ValueError('Incomplete orbit video')


def _mesh(path, assets, shape):
    """Evaluate the same subdivided canonical surface as the AR conditioning path."""
    import torch
    from avatarpointillist.flame_condition.flame import FlameHeadSubdivided

    model = FlameHeadSubdivided(
        300, 100, subdivide_num=1,
        flame_model_path=str(assets / 'flame2023.pkl'),
        flame_lmk_embedding_path=str(assets / 'landmark_embedding_with_eyes.npy'),
        flame_template_mesh_path=str(assets / 'head_template_mesh.obj'),
        flame_mask_path=str(assets / 'FLAME_masks.pkl')).cpu().eval()
    verts = model.get_cano_verts(torch.from_numpy(shape).float()[None])[0].numpy()
    faces = model.faces_up.numpy()
    if (verts.shape[1:] != (3,) or not np.isfinite(verts).all() or
            faces.shape[1:] != (3,) or faces.min() < 0 or faces.max() >= len(verts)):
        raise ValueError('Invalid canonical FLAME mesh')
    with path.open('x', encoding='ascii') as stream:
        np.savetxt(stream, verts, fmt='v %.9g %.9g %.9g')
        np.savetxt(stream, faces + 1, fmt='f %d %d %d')


def _replay_worker():
    """Run FLAME on CPU without changing CUDA visibility or PyTorch state in the caller."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--case', required=True)
    parser.add_argument('--dest', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=0)
    parser.add_argument('--controls', type=Path)
    parser.add_argument('--no-teeth', action='store_true')
    opts = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='', AP_STABLE_INTERP='0', AP_ROTATE_GS='0')
    import torch
    from scripts import drive_flame as driver

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    run, ar = decoder_source(opts.case, opts.run)
    meta = _read(ar / 'generation.json')
    shape_file = Path(meta['source_paths']['flame_path'])
    if sha(shape_file) != _read(run / (opts.case + '-ar.json'))['inputs']['flame_path']:
        raise ValueError('FLAME identity changed after AR')
    with np.load(shape_file, allow_pickle=False) as data:
        shape = data['shape']
        if shape.shape != (300,) or shape.dtype.kind != 'f' or not np.isfinite(shape).all():
            raise ValueError('Invalid FLAME identity')
    _mesh(opts.dest / 'flame_mesh.obj', Path(meta['resolved_paths']['flame_base_path']), shape)
    folder = run / 'decoder' / opts.case
    audit = _read(folder / 'diagnostics/checkpoint_load.json')
    weights = Path(audit['checkpoint_path'])
    if sha(weights) != audit['checkpoint_sha256']:
        raise ValueError('Decoder checkpoint changed after inference')
    assets = ROOT / 'toy_data/flame/flame_assets'
    head = driver.load_head(weights, assets)
    controls = opts.controls or driver.fit_controls(head, assets, opts.dest)
    # The reference driver validates the controls, tests the CPU rasterizer
    # against its exact backend and decodes the whole video before publishing.
    gs = driver.render(opts.case, head, ar, folder, opts.dest, controls, opts.frames,
                       refine_teeth=not opts.no_teeth)
    if _read(opts.dest / 'replay.json')['dental_refinement'] == 'auto':
        np.savez(opts.dest / 'refined.npz', **gs)
    (opts.dest / (opts.case + '-flame.mp4')).rename(opts.dest / 'animation.mp4')


def export_demo(run: Path, case: str, dest: Path, *, frames: int = 0,
                controls: Path | None = None, progress=None, refine_teeth=True):
    """Publish six viewer files in a caller-owned private staging directory."""
    progress = progress or (lambda fraction, text: None)
    run, ar = decoder_source(case, run)
    dest = Path(dest).resolve(strict=True)
    if frames < 0:
        raise ValueError('Frames must be zero (all) or a positive limit')
    if controls is not None:
        controls = Path(controls).resolve(strict=True)
    for name in EXPORTS:
        target = dest / name
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
    progress(0., 'Checking the decoded avatar')
    folder = run / 'decoder' / case
    done = _read(folder / 'decoder-complete.json')
    canonical = folder / 'diagnostics/canonical_gaussian_000.npz'
    receipt = _read(run / (case + '-ar.json'))
    meta = _read(ar / 'generation.json')
    if (meta['sample_id'] != case or meta['status'] != 'complete' or done['case'] != case
            or sha(canonical) != done['canonical_sha256']
            or sha(ar / (STEM + '.npy')) != receipt['sha256'][STEM + '.npy']):
        raise ValueError('Invalid or changed AR or decoder outputs')
    with np.load(canonical, allow_pickle=False) as attrs:
        gs = dict(attrs)
    # Reconstruct the original ordered XYZ float32 PLY from hashed integer tokens.
    ids = np.load(ar / (STEM + '.npy'), allow_pickle=False)
    n = meta['num_points']
    if ids.shape != (1, 4 + 4 * n) or ids.dtype.kind not in 'iu' or n != receipt['contract']['num_points']:
        raise ValueError('Invalid AR token count')
    p = meta['parameters']
    low, high = (np.asarray(p[key], np.float32) for key in ('global_min', 'global_max'))
    xyz = ids[0, 4:].reshape(n, 4)[:, :3] / (p['n_discrete_size'] - 1)
    points = (xyz * (high - low) + low).astype(np.float32)
    with tempfile.TemporaryDirectory(dir=dest, prefix='.export-') as tmp:
        work = Path(tmp)
        _validate_source(points, gs)
        progress(.05, 'Exporting FLAME and rendering the expression sequence')
        cmd = [sys.executable, '-m', 'scripts.demo_export', '--run', str(run), '--case=' + case,
               '--dest', str(work), '--frames', str(frames)]
        if controls is not None:
            cmd += ['--controls', str(controls)]
        if not refine_teeth:
            cmd.append('--no-teeth')
        subprocess.run(cmd, cwd=ROOT, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
        receipt = _read(work / 'replay.json')
        refined = None
        if receipt['dental_refinement'] == 'auto':
            with np.load(work / 'refined.npz', allow_pickle=False) as attrs:
                refined = dict(attrs)
        render_gs = refined if refined is not None else gs
        if receipt['gaussians'] != len(render_gs['xyz']) or receipt['canonical_sha256'] != done['canonical_sha256']:
            raise ValueError('Replay and export use different avatars')
        _export_geometry(work, points, gs, refined)
        _orbit(work, render_gs, progress)
        for name in EXPORTS:
            (work / name).rename(dest / name)
    progress(1., 'Avatar exports ready')
    return {k: receipt[k] for k in ('gaussians', 'dental_refinement', 'dental_reason') if k in receipt}


if __name__ == '__main__':
    _replay_worker()
