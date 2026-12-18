"""Compose a README loop from matching demo exports. No models or GPU required.

    python scripts/build_teaser.py examples/076_FREE examples/097_EMO-3 examples/148_EMO-1 examples/Studio_04 \
        --start 793 --gif assets/demo.gif --mp4 outputs/teaser.mp4

Use shareable portraits and renders. All cameras and poses are decoded input
frames. The middle point display projects successive prefixes of the original
PLY in generation order, with orthographic depth coloring. Its timing is for
visualization only. The input clip must contain at least one full orbit.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 30
TILE = 512
HEADER = 116
WIDTH = 4 * TILE
TITLES = ('Input portrait', 'AR point cloud', 'Gaussian views', 'FLAME motion')
PAPER = '#ffffff'
INK = '#152b3d'
MINT = '#21b99e'
RULE = '#dce4e8'


def title_font():
    for name in ('DejaVuSans-Bold.ttf', 'Arial Bold.ttf', 'LiberationSans-Bold.ttf'):
        try:
            return ImageFont.truetype(name, 42)
        except OSError:
            pass
    return ImageFont.load_default(size=42)


def header():
    image = Image.new('RGB', (WIDTH, HEADER), PAPER)
    draw = ImageDraw.Draw(image)
    font = title_font()
    for i, title in enumerate(TITLES):
        center = (i + .5) * TILE
        draw.text((center, HEADER // 2), title, font=font, fill=INK, anchor='mm')
        if i:
            x, y = TILE * i, HEADER // 2 + 3
            draw.line((x-20, y, x+17, y), fill=MINT, width=5)
            draw.line([(x+3, y-14), (x+18, y), (x+3, y+14)], fill=MINT, width=5)
    return image


def portrait(path):
    with Image.open(path) as source:
        rgba = source.convert('RGBA')
        image = Image.new('RGB', rgba.size, PAPER)
        image.paste(rgba, mask=rgba.getchannel('A'))
        w, h = image.size
        side = max(min(w, h), round(.80 * h))
        tile = Image.new('RGB', (side, side), PAPER)
        tile.paste(image, ((side - w) // 2, -(h - side) // 4))
        return tile.resize((TILE, TILE), Image.Resampling.LANCZOS)


def point_slices(path, frames):
    """Read exactly the binary XYZ layout produced by the AR exporter."""
    fields, raw = path.read_bytes().split(b'end_header\n', 1)
    lines = fields.decode('ascii').splitlines()
    if (len(lines) != 6 or lines[:2] != ['ply', 'format binary_little_endian 1.0'] or
            not lines[2].startswith('element vertex ') or
            lines[3:] != [f'property float {k}' for k in 'xyz']):
        raise ValueError(f'Expected an ordered binary XYZ point cloud at {path}')
    points = np.frombuffer(raw, '<f4').reshape(-1, 3)
    if len(points) != int(lines[2].split()[-1]) or not np.isfinite(points).all() or len(points) <= 249:
        raise ValueError(f'Invalid AR points at {path}')
    # A common view in FLAME coordinates, with small circular splats and a Z-buffer.
    a = np.deg2rad(25)
    x, y, z = points.T
    u, depth = x * np.cos(a) + z * np.sin(a), z * np.cos(a) - x * np.sin(a)
    scale = TILE / .354
    cx, cy = np.rint(TILE / 2 + u * scale).astype(int), np.rint((.187 - y) * scale).astype(int)
    radius = np.arange(-2, 3)
    dx, dy = np.meshgrid(radius, radius)
    disk = dx*dx + dy*dy <= 4
    px, py = cx[:, None] + dx[disk], cy[:, None] + dy[disk]
    valid = (px >= 0) & (px < TILE) & (py >= 0) & (py < TILE)
    idx = np.where(valid, py*TILE + px, TILE*TILE)
    rank = np.clip(1 + (depth+.16)/.25*254, 1, 255).astype(np.uint8)[:, None]
    stops = np.array([[15, 33, 52], [29, 75, 117], [33, 151, 171], [74, 220, 198], [255, 232, 135]])
    palette = np.array([np.interp(np.arange(256), [0, 1, 154, 196, 246], c)
                        for c in stops.T]).T.astype('uint8')
    buffer = np.zeros(TILE*TILE + 1, dtype=np.uint8)
    prev = 0
    for frame in range(frames):
        # Give the static cover a complete cloud. The next pass starts at
        # the 249 conditioning points and reveals the remaining points in order.
        fraction = min(1., ((frame / frames - .1) % 1.) / .72)
        count = 249 + round(fraction * (len(points) - 249))
        if count < prev:
            buffer.fill(0)
            prev = 0
        np.maximum.at(buffer, idx[prev:count], rank[prev:count])
        prev = count
        tile = Image.fromarray(palette[buffer[:-1].reshape(TILE, TILE)])
        tile.paste(MINT, (0, TILE-6, int(TILE * fraction), TILE))
        yield tile


def clip(path, start, count):
    stream = ff.read_frames(str(path), input_params=['-ss', f'{start / FPS:.6f}'])
    try:
        metadata = next(stream)
        if metadata['fps'] != FPS or metadata['size'] != (640, 640):
            raise ValueError(f'Expected a 640x640 demo export at 30 fps in {path}')
        for _ in range(count):
            data = next(stream, None)
            if not data:
                raise ValueError(f'Not enough frames in {path} at offset {start}')
            yield Image.frombytes('RGB', metadata['size'], data).resize((TILE, TILE), Image.Resampling.LANCZOS)
    finally:
        stream.close()


def orbit_frames(path, count):
    # Phase the loop to show a three-quarter view in a static thumbnail.
    offset = count // 10
    if offset:
        yield from clip(path, count - offset, offset)
    yield from clip(path, 0, count - offset)


def check_export(case):
    receipt = json.loads((case / 'demo.json').read_text())
    for name in ('portrait.png', 'point_cloud.ply', 'rotation.mp4', 'animation.mp4'):
        if hashlib.sha256((case / name).read_bytes()).hexdigest() != receipt['sha256'][name]:
            raise ValueError(f'Unexpected file digest for {case / name}')


def compose(cases, start, count, mp4):
    canvas = Image.new('RGB', (WIDTH, HEADER + TILE * len(cases)), PAPER)
    canvas.paste(header())
    rows = []
    for i, case in enumerate(cases):
        check_export(case)
        y = HEADER + i * TILE
        canvas.paste(portrait(case / 'portrait.png'), (0, y))
        rows.append((y, point_slices(case / 'point_cloud.ply', count),
                     orbit_frames(case / 'rotation.mp4', count),
                     clip(case / 'animation.mp4', start, count)))
    writer = ff.write_frames(str(mp4), canvas.size, fps=FPS, codec='libx264', quality=None,
                              macro_block_size=1, output_params=['-movflags', '+faststart',
                                                               '-threads', '4', '-crf', '14'])
    writer.send(None)
    try:
        for _ in range(count):
            for y, points, orbit, motion in rows:
                canvas.paste(next(points), (TILE, y))
                canvas.paste(next(orbit), (2*TILE, y))
                canvas.paste(next(motion), (3*TILE, y))
                canvas.paste(RULE, (0, y, WIDTH, y+2))
                canvas.paste(RULE, (3*TILE, y, 3*TILE+2, y+TILE))
            writer.send(canvas.tobytes())
    finally:
        writer.close()
    if ff.count_frames_and_secs(str(mp4))[0] != count:
        raise RuntimeError('Incomplete MP4')


def make_gif(source, target, width, rate):
    base = [ff.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-i', str(source)]
    scale = f'fps={rate}:round=up,scale={width}:-2:flags=lanczos'
    with tempfile.TemporaryDirectory() as td:
        palette = str(Path(td) / 'palette.png')
        subprocess.run([*base, '-vf', scale + ',palettegen', '-frames:v', '1', palette], check=True)
        subprocess.run([*base, '-i', palette, '-filter_complex',
                        f'[0:v]{scale}[rgb];[rgb][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle',
                        '-loop', '0', str(target)], check=True)
    with Image.open(target) as gif:
        if gif.info.get('loop') != 0 or gif.n_frames < 2:
            raise RuntimeError('Expected a looping GIF')
        print(gif.size, gif.n_frames, 'frames', target.stat().st_size, 'bytes')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cases', nargs='+', type=Path, help='One demo directory per row')
    p.add_argument('--gif', type=Path, default=Path('assets/demo.gif'))
    p.add_argument('--mp4', type=Path, default=Path('outputs/teaser.mp4'))
    p.add_argument('--start', default=0, type=int, help='First motion frame, e.g. 793 for the reference clip')
    p.add_argument('--frames', default=180, type=int, help='Number of frames to use per 30 fps video')
    p.add_argument('--width', default=1024, type=int, help='GIF width')
    p.add_argument('--fps', default=15, type=int, help='GIF frame rate')
    args = p.parse_args()
    if args.frames < 2 or args.start < 0 or not (1 <= args.fps <= 30) or args.width < 128:
        p.error('Invalid teaser settings')
    if args.gif.suffix.lower() != '.gif' or args.mp4.suffix.lower() != '.mp4':
        p.error('Use .gif and .mp4 output filenames')
    if any(args.mp4.resolve() == (c / filename).resolve()
           for c in args.cases for filename in ('animation.mp4', 'rotation.mp4')):
        p.error('Preserve the original source videos')
    for path in (args.gif, args.mp4):
        path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.mp4.parent) as td, \
            tempfile.TemporaryDirectory(dir=args.gif.parent) as gd:
        mp4, gif = Path(td) / args.mp4.name, Path(gd) / args.gif.name
        compose(args.cases, args.start, args.frames, mp4)
        make_gif(mp4, gif, args.width, args.fps)
        mp4.replace(args.mp4)
        gif.replace(args.gif)
    print(args.mp4, args.gif)


if __name__ == '__main__':
    main()
