"""Training examples for image- and FLAME-conditioned geometry generation."""

import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[3]
CAMERAS = (2, 4, 6, 8, 10, 12)
IMAGE_NAME = re.compile(r"(\d{5,})_(\d{2})\.png")


def unique_mapping(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"Duplicate manifest key {key!r}")
        data[key] = value
    return data


def load_manifest(path, root=ROOT):
    """Read an ID mapping or its historical one-element list representation."""
    with (root / path).open(encoding="utf-8") as stream:
        data = json.load(stream, object_pairs_hook=unique_mapping)
    if isinstance(data, list) and len(data) == 1:
        data = data[0]
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected a nonempty sample mapping or a one-item list containing it")
    for sample_id, record in data.items():
        if not sample_id.strip() or not isinstance(record, dict):
            raise ValueError(f"Invalid AR training record for {sample_id!r}")
        for key in ("base_path", "img_path"):
            if not isinstance(record.get(key), str) or not record[key].strip():
                raise ValueError(f"Missing or empty {key} for sample {sample_id}")
            record[key] = root / Path(record[key]).expanduser()
        for file in (record["base_path"] / "point_cloud.ply",
                     record["base_path"] / "flame_param.npz",
                     record["img_path"] / "sequences_trainval.txt"):
            if not file.is_file():
                raise FileNotFoundError(f"{sample_id}: missing {file}")
    return data


def choose_image(union, rng):
    """Use available original camera/time choices even for sparse sequences."""
    names = (union / "sequences_trainval.txt").read_text(encoding="utf-8").splitlines()
    sequences = [union.parent / name.strip() / "images" for name in names if name.strip()]
    sequences = [folder for folder in sequences if folder.is_dir()]
    for idx in rng.permutation(len(sequences)):
        views = {}
        folder = sequences[idx]
        transforms = folder.parent / "transforms.json"
        if transforms.is_file():
            frames = json.loads(transforms.read_text(encoding="utf-8"))["frames"]
            paths = (folder.parent / frame["file_path"] for frame in frames)
        else:
            paths = folder.glob("*.png")
        for path in paths:
            if path.parent != folder:
                continue
            match = IMAGE_NAME.fullmatch(path.name)
            if match and int(match[2]) in CAMERAS:
                views.setdefault(int(match[2]), []).append(path)
        if views:
            frames = sorted(views[rng.choice(sorted(views))], key=lambda p: int(p.stem.split("_")[0]))
            n = len(frames)
            return frames[rng.choice([0, n // 4, n // 2, n - 1])]
    raise FileNotFoundError(f"No training images for cameras {CAMERAS} listed in {union}")


def to_rgb_image(image, target_size=512):
    """Composite alpha and center the portrait on a white square as in inference."""
    rgba = image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    rgb = Image.alpha_composite(white, rgba).convert("RGB")
    side = max(rgb.size)
    square = Image.new("RGB", (side, side), "white")
    square.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
    return square.resize((target_size, target_size), Image.Resampling.LANCZOS)


def quantize_coords_numpy(coords, num_bins=1024, coord_range=(0.0, 1.0)):
    lo, hi = coord_range
    scaled = (np.clip(coords, lo, hi) - lo) / (hi - lo)
    return np.floor(scaled * (num_bins - 1)).astype(np.int64)


def load_points(path, num_faces):
    from plyfile import PlyData

    vertices = PlyData.read(str(path))["vertex"]
    xyz = np.stack([vertices[key] for key in ("x", "y", "z")], axis=1).astype(np.float32)
    if not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError(f"{path}: expected nonempty, finite point coordinates")
    keys = [p.name for p in vertices.properties if p.name.startswith("binding")]
    if len(keys) != 1:
        raise ValueError(f"{path}: expected one binding channel, got {keys}")
    binding = np.asarray(vertices[keys[0]])
    if (not np.isfinite(binding).all() or np.any(binding != np.floor(binding))
            or np.any(binding < 0) or np.any(binding >= num_faces)):
        raise ValueError(f"{path}: expected integer face IDs in [0, {num_faces})")
    return xyz, binding.astype(np.int64)


class DataHeadARGPT:
    def __init__(self, args, device, test=False):
        self.data = load_manifest(args.file_path_train)
        self.all_id = list(self.data)
        self.device = device
        self.test = test
        self.seed = args.seed
        self.epoch = 0
        self.bound_upper = np.array(args.global_max, dtype=np.float32)
        self.bound_lower = np.array(args.global_min, dtype=np.float32)
        if (self.bound_lower.shape != (3,) or self.bound_upper.shape != (3,)
                or not np.isfinite([self.bound_lower, self.bound_upper]).all()
                or not np.all(self.bound_upper > self.bound_lower)):
            raise ValueError("Expected finite, strictly ordered global_min and global_max triples")
        self.window_size = args.window_size
        self.coord_bins = args.n_discrete_size
        self.num_faces = args.num_faces
        self.bos_token_id = self.num_faces + self.coord_bins
        self.eos_token_id = self.bos_token_id + 1

        from transformers import AutoImageProcessor
        from avatarpointillist.argeometry.dataset.data_utils import ConsistentPointSampler
        from avatarpointillist.flame_condition.flame import FlameHead, FlameHeadSubdivided

        self.dino_img_processor = AutoImageProcessor.from_pretrained(args.dino_path, local_files_only=True)
        paths = dict(
            flame_model_path=f"{args.flame_base_path}/flame2023.pkl",
            flame_lmk_embedding_path=f"{args.flame_base_path}/landmark_embedding_with_eyes.npy",
            flame_template_mesh_path=f"{args.flame_base_path}/head_template_mesh.obj",
            flame_mask_path=f"{args.flame_base_path}/FLAME_masks.pkl",
        )
        self.flame_model = FlameHead(300, 100, **paths).to(device).eval()
        self.flame_model_subdivided = FlameHeadSubdivided(300, 100, **paths, subdivide_num=1).to(device).eval()
        self.sampler = ConsistentPointSampler(
            template_vertices=self.flame_model_subdivided.v_template_up,
            faces=self.flame_model_subdivided.faces_up,
            n_points=args.n_sample_points,
            face_npy_path=args.face_npy_path,
            index_npy_path=args.index_npy_path,
        ).to(device)
        if len(self.sampler.face_indices) != args.n_sample_points:
            raise ValueError("n_sample_points does not match the sampling template")

    def __len__(self):
        return len(self.all_id)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def sort_point_cloud(self, xyz, binding):
        """Sort by quantized Y, X, Z. Only face IDs get a vocabulary offset."""
        normalized = (xyz - self.bound_lower) / (self.bound_upper - self.bound_lower)
        coords = quantize_coords_numpy(normalized, self.coord_bins, (0.0, 1.0))
        order = np.lexsort((coords[:, 2], coords[:, 0], coords[:, 1]))
        return np.column_stack((coords, binding.reshape(-1) + self.coord_bins))[order].reshape(-1)

    def get_geometry(self, base):
        from avatarpointillist.argeometry.dataset.data_utils import compute_face_orientation

        xyz, binding = load_points(base / "point_cloud.ply", self.num_faces)
        with np.load(base / "flame_param.npz", allow_pickle=False) as params:
            identity = params["shape"]
            if identity.shape not in ((300,), (1, 300)) or not np.isfinite(identity).all():
                raise ValueError(f"{base}: invalid FLAME identity")
            shape = torch.as_tensor(identity, dtype=torch.float32, device=self.device).reshape(1, 300)

        # Use a neutral expression and no offsets, as in the prefix builder.
        _, vertices = self.flame_model(
            shape, *(shape.new_zeros(1, size) for size in (100, 3, 3, 3, 6, 3)),
            zero_centered_at_root_node=False, return_landmarks=False, return_verts_cano=True,
        )
        faces = self.flame_model.faces
        center = vertices[0, faces].mean(dim=-2)
        rotation, scale = compute_face_orientation(vertices[0], faces, return_scale=True)
        ids = torch.as_tensor(binding, device=self.device)
        local = torch.as_tensor(xyz, device=self.device)
        canonical = torch.bmm(rotation[ids], local[..., None]).squeeze(-1) * scale[ids] + center[ids]
        if not torch.isfinite(canonical).all():
            raise ValueError(f"{base}: nonfinite canonical geometry")
        sequence = self.sort_point_cloud(canonical.cpu().numpy(), binding)

        template = self.flame_model_subdivided.get_cano_verts(shape)
        points, normals = self.sampler.sample(template)
        points, normals = points[0].cpu().numpy(), normals[0].cpu().numpy()
        extent = np.abs(points).max()
        if not np.isfinite(extent) or extent == 0 or not np.isfinite(normals).all():
            raise ValueError(f"{base}: invalid sampled geometry")
        return sequence, np.concatenate((points / extent * 0.99, normals), axis=1)

    @torch.no_grad()
    def __getitem__(self, idx):
        # Per-example randomness is independent of loader prefetch and skipped batches.
        rng = np.random.default_rng([self.seed, self.epoch, idx])
        record = self.data[self.all_id[idx]]
        with Image.open(choose_image(record["img_path"], rng)) as image:
            portrait = to_rgb_image(image)
        pixels = self.dino_img_processor(images=portrait, return_tensors="pt").pixel_values[0]
        tokens, pc_normal = self.get_geometry(record["base_path"])
        sequence = np.concatenate(([self.bos_token_id] * 4, tokens, [self.eos_token_id] * 4))
        if not self.test and len(sequence) > self.window_size:
            start = 4 * rng.integers((len(sequence) - self.window_size) // 4 + 1)
            sequence = sequence[start:start + self.window_size]
        return {"dino_img": pixels, "sequence": sequence, "pc_normal": pc_normal}
