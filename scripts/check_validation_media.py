#!/usr/bin/env python3
"""Decode a 16-view, two-time-frame case and make reviews from the encoded RGB.

Requires numpy, Pillow and imageio-ffmpeg; never imports the model or uses a GPU.
PASS means the media contract passed, not that the avatar looks correct.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def record(path, root):
    return {'path': path.relative_to(root).as_posix(),
            'bytes': path.stat().st_size, 'sha256': sha256(path)}


def decode(path):
    # read_frames alone can overlook a damaged final packet. First ask ffmpeg to
    # make decoding errors fatal, then count the actual decoded RGB frames.
    process = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-v', 'error', '-xerror', '-i', str(path),
         '-map', '0:v:0', '-f', 'null', '-'],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    require(process.returncode == 0 and not process.stderr.strip(),
            f'Decode error in {path}: {process.stderr[-1500:]}')
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt='rgb24')
    try:
        metadata = next(reader)
        width, height = metadata['size']
        frames = [np.frombuffer(frame, np.uint8).reshape(height, width, 3).copy()
                  for frame in reader]
    finally:
        reader.close()
    return frames, {'decoded_frames': len(frames), 'width': width,
                    'height': height, 'fps': float(metadata['fps'])}


def error_stats(actual, expected):
    delta = actual.astype(np.float32) - expected.astype(np.float32)
    absolute = np.abs(delta)
    mse = float(np.mean(delta * delta, dtype=np.float64))
    return {'mae_u8': float(np.mean(absolute, dtype=np.float64)),
            'rmse_u8': float(np.sqrt(mse)), 'max_abs_u8': float(absolute.max())}


def encode(path, frames, fps):
    first = frames[0]
    height, width = first.shape[:2]
    size = (width + width % 2, height + height % 2)
    writer = imageio_ffmpeg.write_frames(
        str(path), size, fps=fps, codec='libx264', pix_fmt_in='rgb24',
        pix_fmt_out='yuv420p', quality=8, macro_block_size=1,
        output_params=['-movflags', '+faststart', '-threads', '1'])
    writer.send(None)
    try:
        for frame in frames:
            require(frame.shape == first.shape, 'Unequal review frame sizes')
            padded = np.pad(frame, ((0, height % 2), (0, width % 2), (0, 0)), mode='edge')
            writer.send(np.ascontiguousarray(padded))
    finally:
        writer.close()


def thumbnail(frame, width, height):
    image = Image.fromarray(frame)
    image.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', (width, height), 'white')
    canvas.paste(image, ((width - image.width) // 2, (height - image.height) // 2))
    return canvas


def make_reviews(views, review):
    # Every row of a cell is explicitly t0 or t1; the source camera order is
    # unchanged. No interpolation, re-rendering, or reference panel is used.
    thumb_w, thumb_h, label = 190, 280, 22
    sheet = Image.new('RGB', (4 * 2 * thumb_w, 4 * (thumb_h + label)), 'white')
    draw = ImageDraw.Draw(sheet)
    for view in range(16):
        x, y = (view % 4) * 2 * thumb_w, (view // 4) * (thumb_h + label)
        for timestep in range(2):
            draw.text((x + timestep * thumb_w + 5, y + 5),
                      f'view {view:02d} / t{timestep}', fill='black')
            sheet.paste(thumbnail(views[view][timestep], thumb_w, thumb_h),
                        (x + timestep * thumb_w, y + label))
    sheet.save(review / 'contact.png')
    for name, view in [('front', 10), ('side', 0)]:
        height, width = views[view][0].shape[:2]
        pair = Image.new('RGB', (2 * width, height + 26), 'white')
        draw = ImageDraw.Draw(pair)
        for timestep in range(2):
            draw.text((timestep * width + 8, 7), f'view {view:02d} / t{timestep}', fill='black')
            pair.paste(Image.fromarray(views[view][timestep]), (timestep * width, 26))
        pair.save(review / f'{name}.png')
    # A slideshow of the existing t0 camera views, not a synthesized orbit or
    # evidence of temporal animation. Hold each view for 0.4 s at 20 fps.
    orbit = []
    for view in range(16):
        height, width = views[view][0].shape[:2]
        canvas = Image.new('RGB', (width, height + 26), 'white')
        canvas.paste(Image.fromarray(views[view][0]), (0, 26))
        ImageDraw.Draw(canvas).text((8, 7), f't0 camera tour / view {view:02d}', fill='black')
        orbit.extend([np.asarray(canvas)] * 8)
    encode(review / 'orbit.mp4', orbit, 20)


def top_level_bool(path, key):
    if path is None:
        return None
    match = re.search(r'^' + re.escape(key) + r':\s*(true|false)\s*(?:#.*)?$',
                      path.read_text(), re.MULTILINE | re.IGNORECASE)
    return None if match is None else match.group(1).lower() == 'true'


def unique(root, pattern, required=True):
    paths = sorted(root.rglob(pattern))
    require(len(paths) <= 1 and (paths or not required),
            f'Expected {"one" if required else "at most one"} {pattern}, found {len(paths)}')
    return paths[0] if paths else None


def verify(directory, review, max_mae=5.0):
    directory, review = Path(directory).resolve(), Path(review).resolve()
    require(directory.is_dir(), f'Not a directory: {directory}')
    require(review != directory and directory not in review.parents,
            '--review must be outside --directory so reviews cannot become input videos')
    require(max_mae > 0, '--max-mae must be positive')
    raw_path = unique(directory, 'raw_rgb_float32.npy')
    raw = np.load(raw_path, mmap_mode='r', allow_pickle=False)
    require(raw.ndim == 4 and raw.shape[0] == 32 and raw.shape[-1] == 3,
            f'Expected raw RGB [32,H,W,3], got {raw.shape}')
    require(np.issubdtype(raw.dtype, np.floating), f'Raw RGB is not float: {raw.dtype}')
    _, height, width, _ = raw.shape
    raw_min, raw_max = float('inf'), float('-inf')
    for frame in raw:
        require(np.isfinite(frame).all(), 'Non-finite raw RGB')
        raw_min, raw_max = min(raw_min, float(frame.min())), max(raw_max, float(frame.max()))
    videos = sorted(directory.rglob('*.mp4'))
    require(len(videos) == 17, f'Expected 17 source MP4 files, found {len(videos)}')
    by_view = {}
    for path in videos:
        match = re.fullmatch(r'gen_view_(\d{2})\.mp4', path.name)
        if match:
            view = int(match.group(1))
            require(view not in by_view, f'Duplicate camera {view}: {path}')
            by_view[view] = path
    require(set(by_view) == set(range(16)), 'Expected exactly gen_view_00 through gen_view_15')
    grid_path, = [path for path in videos if path not in by_view.values()]
    views, media, raw_comparisons = {}, [], []
    expected_sizes = {(width, height), (width + width % 2, height + height % 2)}
    for view, path in sorted(by_view.items()):
        frames, info = decode(path)
        require(info['decoded_frames'] == 2, f'{path}: expected 2 frames, got {info}')
        require(abs(info['fps'] - 20) < 0.01, f'{path}: expected 20 fps, got {info}')
        require((info['width'], info['height']) in expected_sizes,
                f'{path}: encoded size {info} differs from raw size {(width, height)}')
        views[view] = [frame[:height, :width] for frame in frames]
        comparisons = []
        for timestep in range(2):
            raw_index = timestep * 16 + view
            expected = (np.clip(raw[raw_index], 0, 1) * 255).astype(np.uint8)
            metrics = error_stats(views[view][timestep], expected)
            require(metrics['mae_u8'] <= max_mae,
                    f'Raw/encoded mismatch: camera {view}, t{timestep}, {metrics}')
            comparisons.append({'time_index': timestep, 'raw_index': raw_index, **metrics})
        raw_comparisons.append({'view': view, 'frames': comparisons})
        media.append({**record(path, directory), **info, 'role': 'generated_view',
                      'view': view, 'rendered_width': width, 'rendered_height': height,
                      'padding_right': info['width'] - width,
                      'padding_bottom': info['height'] - height})

    grid_frames, grid_info = decode(grid_path)
    require(grid_info['decoded_frames'] == 2 and abs(grid_info['fps'] - 20) < 0.01,
            f'Grid must contain 2 frames at 20 fps, got {grid_info}')
    require(grid_info['height'] == 4 * height, 'Expected a four-row camera grid')
    require(grid_info['width'] % (4 * width) == 0, 'Grid width is not a whole number of panels')
    panel_count = grid_info['width'] // (4 * width)
    require(1 <= panel_count <= 5, f'Unexpected grid panel count: {panel_count}')
    panel_mae, per_panel = [], []
    for panel in range(panel_count):
        matches = []
        for timestep in range(2):
            for view in range(16):
                x = ((view % 4) * panel_count + panel) * width
                y = (view // 4) * height
                tile = grid_frames[timestep][y:y + height, x:x + width]
                metrics = error_stats(tile, views[view][timestep])
                matches.append({'view': view, 'time_index': timestep, **metrics})
        per_panel.append(matches)
        panel_mae.append(float(np.mean([entry['mae_u8'] for entry in matches])))
    generated_panel = int(np.argmin(panel_mae))
    require(all(entry['mae_u8'] <= max_mae for entry in per_panel[generated_panel]),
            f'Grid tiles do not match individual view videos: panel MAE {panel_mae}')
    config = unique(directory, 'resolved_config.yaml', required=False)
    vis_ref = top_level_bool(config, 'vis_ref')
    # lam.py prepends a reference panel when vis_ref is true. Confirm the
    # actual generated-panel offset and repeated reference pixels, not just YAML.
    reference_present = generated_panel == 1
    require(generated_panel in (0, 1), f'Unexpected generated panel {generated_panel}')
    if vis_ref is not None:
        require(reference_present == vis_ref,
                f'vis_ref={vis_ref} disagrees with generated panel {generated_panel}')
    reference = {'present': reference_present, 'configured_vis_ref': vis_ref}
    if reference_present:
        first = grid_frames[0][:height, :width]
        ref_mae = []
        for timestep in range(2):
            for view in range(16):
                x, y = (view % 4) * panel_count * width, (view // 4) * height
                tile = grid_frames[timestep][y:y + height, x:x + width]
                ref_mae.append(error_stats(tile, first)['mae_u8'])
        require(max(ref_mae) <= max_mae, 'Reference panel is not repeated across all camera/time tiles')
        reference.update({'repeated_reference_max_mae_u8': max(ref_mae),
                          'panel_index': 0})
    media.append({**record(grid_path, directory), **grid_info, 'role': 'grid',
                  'grid_rows': 4, 'grid_columns': 4, 'panels_per_camera': panel_count,
                  'generated_panel_index': generated_panel, 'reference': reference,
                  'each_panel_mean_mae_to_generated_u8': panel_mae,
                  'generated_tile_comparisons': per_panel[generated_panel]})
    review.mkdir(parents=True, exist_ok=True)
    make_reviews(views, review)
    orbit_frames, orbit_info = decode(review / 'orbit.mp4')
    require(len(orbit_frames) == 128 and abs(orbit_info['fps'] - 20) < 0.01,
            f'Review orbit failed its decode contract: {orbit_info}')
    artifacts = []
    for name in ('contact.png', 'front.png', 'side.png', 'orbit.mp4'):
        path = review / name
        item = record(path, review)
        if path.suffix == '.png':
            with Image.open(path) as image:
                item.update({'width': image.width, 'height': image.height})
        else:
            item.update(orbit_info)
        artifacts.append(item)
    return {'status': 'PASS', 'verified_at_unix': time.time(),
            'source_directory': str(directory), 'review_directory': str(review),
            'source_path_base': 'source_directory', 'review_path_base': 'review_directory',
            'video_count': 17, 'single_view_image_count': 32,
            'raw_rgb': {**record(raw_path, directory), 'shape': list(raw.shape),
                        'dtype': str(raw.dtype), 'min': raw_min, 'max': raw_max,
                        'order': 'time-major: raw_index = time_index * 16 + camera_index'},
            'raw_comparison': {'max_allowed_mae_u8': max_mae,
                               'conversion': 'floor(255 * clip(raw,0,1)); exclude final codec padding',
                               'views': raw_comparisons},
            'videos': media, 'review_artifacts': artifacts,
            'preview_source': 'decoded individual generated-view videos, cropped to raw render extent',
            'orbit_semantics': 't0 camera tour: 16 existing views in index order, 8 repeats each; no interpolation or new motion',
            'visual_quality': 'NOT_ASSESSED_BY_THIS_SCRIPT'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--review', required=True, type=Path)
    parser.add_argument('--max-mae', default=5.0, type=float,
                        help='Maximum per-frame mean codec error on the 0..255 scale (default: 5)')
    args = parser.parse_args()
    try:
        result = verify(args.directory, args.review, args.max_mae)
    except Exception as error:
        # Do not leave an earlier PASS visible after a failed recheck.
        result = {'status': 'FAILED', 'error': f'{type(error).__name__}: {error}',
                  'verified_at_unix': time.time(), 'visual_quality': 'NOT_ASSESSED_BY_THIS_SCRIPT'}
        if args.review.resolve() != args.directory.resolve() and args.directory.resolve() not in args.review.resolve().parents:
            args.review.mkdir(parents=True, exist_ok=True)
            (args.review / 'media.json').write_text(json.dumps(result, indent=2) + '\n')
        raise
    (args.review / 'media.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'videos': result['video_count'],
                      'single_view_images': result['single_view_image_count'],
                      'review': str(args.review.resolve())}))


if __name__ == '__main__':
    main()
