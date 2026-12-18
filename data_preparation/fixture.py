"""Create tiny synthetic tracked inputs for a GSA installation smoke test only."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .checks import MOTION


def write_sequence(folder, variant=0):
    (folder / "images").mkdir(parents=True)
    shape = np.zeros(300, dtype=np.float32)
    shape[0] = variant / 4
    np.savez(folder / "canonical_flame_param.npz", shape=shape)
    motion = {k: np.zeros((1, n), dtype=np.float32) for k, n in MOTION.items()}
    offset = np.zeros((1, 5023, 3), dtype=np.float32)
    np.savez(folder / "frame.npz", shape=shape, static_offset=offset, **motion)
    frames = []
    for cam in (2, 6, 8):
        rgb = f"images/00000_{cam:02d}.png"
        image = Image.new("RGBA", (128, 128), (255, 255, 255, 0))
        ImageDraw.Draw(image).ellipse((38, 26, 90, 96), fill=(132 + variant % 100, 143, 151 - (variant * 31) % 100, 255))
        image.save(folder / rgb)
        c2w = np.eye(4)
        c2w[:3, 3] = [(cam - 6) * .01, 0, .65]
        frames.append(dict(file_path=rgb, flame_param_path="frame.npz", timestep_index=0,
                           camera_index=cam, fl_x=170, fl_y=170, cx=64, cy=64, w=128, h=128,
                           transform_matrix=c2w.tolist()))
    (folder / "transforms.json").write_text(json.dumps({
        "timestep_indices": [0], "camera_indices": [2, 6, 8], "frames": frames}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="A new, isolated directory")
    parser.add_argument("--subjects", type=int, default=1, help="Generate IDs 001 through the requested count")
    args = parser.parse_args()
    if not 1 <= args.subjects <= 999:
        parser.error("Choose between 1 and 999 synthetic subjects")
    args.data_root.mkdir(parents=True, exist_ok=False)
    for variant in range(args.subjects):
        for name in ("EMO-1", "FREE"):
            write_sequence(args.data_root / "tracked" / f"{variant + 1:03d}" / name, variant)
