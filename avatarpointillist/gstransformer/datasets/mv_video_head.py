# Copyright (c) 2024-2025, The Alibaba 3DAIGC Team Authors. 
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tracked multi-view sequences paired with one trusted AR export per identity."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from ..utils.camera_contract import inclusive_crop_bounds


def _tensor(array, shape, name):
    if array.shape != shape or array.dtype.kind != "f":
        raise ValueError(f"{name}: expected floating {shape}, got {array.shape} {array.dtype}")
    array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return torch.from_numpy(array)


def load_ar_export(directory):
    """Read the unmodified test_ar.py output. The point file is a pickled dict."""
    directory = Path(directory)
    data = np.load(directory / "new_point_data.npy", allow_pickle=True).item()
    n = len(data["xyz"])
    if not n:
        raise ValueError(f"empty AR export in {directory}")
    xyz = _tensor(data["xyz"], (n, 3), "xyz")
    binding = np.asarray(data["binding"])
    if binding.shape == (n, 1):
        binding = binding[:, 0]
    if binding.shape != (n,) or binding.dtype.kind not in "iu" or binding.min() < 0 or binding.max() >= 10144:
        raise ValueError(f"binding must contain {n} integer face indices in [0, 10144)")
    # 4 BOS tokens, but only 3 rows precede the predictor of the first x.
    path = directory / "topk_1_topp_0.95_temp_0.0_embed.npy"
    features = np.load(path, mmap_mode="c")
    if features.shape != (1, 4 * n + 3, 1024):
        raise ValueError(f"{path}: expected [1, {4*n+3}, 1024] for {n} points, got {features.shape}")
    with np.load(directory / "gs_interp.npz") as interp:
        lbs = _tensor(interp["my_lbs_weights"], (n, 5), "my_lbs_weights")
        dirs = _tensor(interp["my_shapedirs_up"], (n, 3, 400), "my_shapedirs_up")
    return {
        "gs_xyz": xyz,
        "gs_binding": torch.from_numpy(binding.astype(np.int64, copy=False)),
        "ar_features": _tensor(features[0, 3:], (4 * n, 1024), "ar_features"),
        "my_lbs_weights": lbs,
        "my_shapedirs_up": dirs,
    }


def _vector(params, name, dim):
    value = params[name]
    if value.shape == (1, dim):
        value = value[0]
    return _tensor(value, (dim,), name)


def _image(root, frame, resolution, bg, enlarge):
    """Composite, pad, crop and resize while keeping calibrated off-centre cameras."""
    with Image.open(root / frame["file_path"]) as image:
        rgb = np.array(image.convert("RGB"), dtype=np.float32) / 255
        if frame.get("fg_mask_path"):
            with Image.open(root / frame["fg_mask_path"]) as matte:
                mask = np.array(matte.convert("L")) > 180
        elif "A" in image.getbands():
            mask = np.array(image.getchannel("A")) > 127
        else:
            raise ValueError("RGB frame requires fg_mask_path")
    h, w = rgb.shape[:2]
    if mask.shape != (h, w):
        raise ValueError(f"mask {mask.shape} does not match frame {(h, w)}")
    side = max(h, w)
    left, top = (side - w) // 2, (side - h) // 2
    pad = (top, side - h - top, left, side - w - left)
    rgb = cv2.copyMakeBorder(np.where(mask[..., None], rgb, bg), *pad,
                             cv2.BORDER_CONSTANT, value=(bg, bg, bg))
    mask = cv2.copyMakeBorder(mask.astype(np.float32), *pad, cv2.BORDER_CONSTANT)
    x0, y0, x1, y1 = inclusive_crop_bounds(mask, 1.0, (enlarge, enlarge))
    rgb = cv2.resize(rgb[y0:y1, x0:x1], (resolution, resolution), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask[y0:y1, x0:x1], (resolution, resolution), interpolation=cv2.INTER_AREA)

    c2w = _tensor(np.asarray(frame["transform_matrix"], dtype=np.float32), (4, 4), "transform_matrix")
    c2w[:3, 1:3] *= -1
    intr = torch.eye(4)
    # Intrinsics may refer to the original resolution in a downscaled export.
    sx, sy = w / frame.get("w", w), h / frame.get("h", h)
    intr[0, 0], intr[1, 1] = frame["fl_x"] * sx, frame["fl_y"] * sy
    intr[0, 2], intr[1, 2] = frame["cx"] * sx + left - x0, frame["cy"] * sy + top - y0
    intr[0] *= resolution / (x1 - x0)
    intr[1] *= resolution / (y1 - y0)
    if not torch.isfinite(intr).all() or min(intr[0, 0], intr[1, 1]) <= 0:
        raise ValueError("invalid intrinsic matrix")
    return torch.from_numpy(rgb).permute(2, 0, 1), torch.from_numpy(mask)[None], c2w, intr


class MV_VideoHeadDataset(Dataset):
    def __init__(self, data, split, seed):
        self.root = Path(data.root_dirs)
        self.cfg = data.dataset
        self.train = split == "train"
        self.seed, self.epoch = seed, 0
        self.uids = json.loads(Path(data[f"{split}_ids"]).read_text())
        self.exports = json.loads(Path(data.gs_dirs).read_text())
        if not isinstance(self.uids, list) or not self.uids:
            raise ValueError(f"{split} must be a non-empty JSON array of ID_sequence strings")
        self.identities = set()
        for uid in self.uids:
            if not isinstance(uid, str):
                raise ValueError(f"{split} must contain only string IDs, got {uid!r}")
            identity, _, sequence = uid.partition("_")
            if not sequence or not identity or "/" in uid or ".." in uid:
                raise ValueError(f"invalid sequence ID {uid!r}")
            if not self.exports.get(f"sample_{identity}", {}).get("base_path"):
                raise ValueError(f"{uid}: missing sample_{identity}.base_path in {data.gs_dirs}")
            self.identities.add(identity)

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, index):
        uid = self.uids[index]
        identity, seq = uid.split("_", 1)
        root = self.root / identity / seq
        export = self.exports[f"sample_{identity}"]["base_path"]
        try:
            sample = self._load_frames(index, root)
            sample.update(load_ar_export(export))
        except Exception as exc:
            raise ValueError(f"decoder sample {uid} ({root}, {export}): {exc}") from exc
        return {"uid": uid, **sample}

    def _load_frames(self, index, root):
        cfg = self.cfg
        frames = json.loads((root / "transforms.json").read_text())["frames"]
        if not frames:
            raise ValueError("transforms.json has no frames")
        # Derive augmentations from sample/epoch, independent of worker count and prefetch.
        rng = np.random.default_rng([self.seed, self.epoch, index])
        count = cfg.sample_side_views + 1
        if not self.train:
            indices = np.linspace(0, len(frames)-1, count).round().astype(int)
        elif len(frames) > count and rng.random() < .7:
            indices = [rng.choice(chunk) for chunk in np.array_split(np.arange(len(frames)), count)]
        else:
            indices = rng.choice(len(frames), count, replace=len(frames) < count)

        def read(idx, size):
            bg = float(rng.choice([0., .5, 1.])) if self.train else 1.
            enlarge = rng.uniform(*cfg.enlarge_ratio) if self.train else 1.
            return (*_image(root, frames[idx], size, bg, enlarge), torch.full((3,), bg))

        params = {"expr": 100, "rotation": 3, "neck_pose": 3, "jaw_pose": 3,
                  "eyes_pose": 6, "translation": 3}
        views, motion = [], []
        for idx in indices:
            try:
                views.append(read(idx, cfg.render_image_res))
                with np.load(root / frames[idx]["flame_param_path"]) as flame:
                    motion.append({k: _vector(flame, k, dim) for k, dim in params.items()})
            except Exception as exc:
                raise ValueError(f"frame {idx}: {exc}") from exc
        rgbs, masks, poses, intrs, backgrounds = map(torch.stack, zip(*views))
        src, _, src_pose, src_intr, _ = read(indices[0], round(cfg.source_image_res / 14) * 14)
        with np.load(root / "canonical_flame_param.npz") as canonical:
            betas = _vector(canonical, "shape", 300)
        return {
            "source_rgbs": src[None], "source_c2ws": src_pose[None], "source_intrs": src_intr[None],
            "render_image": rgbs, "render_mask": masks, "c2ws": poses, "intrs": intrs,
            "render_bg_colors": backgrounds, "betas": betas,
            **{k: torch.stack([m[k] for m in motion]) for k in params},
        }
