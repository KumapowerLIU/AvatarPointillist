"""CPU checks for the on-disk contracts shared by fitting, AR and decoder training."""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from ar_output_audit import validate_fixed_output
from check_ar_prefix import MEAN_FLOOR_SHA256, load_prefix_tokens

MOTION = dict(expr=100, rotation=3, neck_pose=3, jaw_pose=3, eyes_pose=6, translation=3)
STEM = "topk_1_topp_0.95_temp_0.0"
IMAGE = re.compile(r"images/(\d{5,})_(02|04|06|08|10|12)\.png")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file(path):
    path = Path(path)
    require(path.is_file() and path.stat().st_size, f"Missing or empty file {path}")
    return path


def load(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate key {key} in {path}")
            result[key] = value
        return result

    return json.loads(file(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def array(value, shape, label, kinds="ifu"):
    require(isinstance(value, np.ndarray) and value.shape == shape, f"{label} must have shape {shape}")
    require(value.dtype.kind in kinds and np.isfinite(value).all(), f"Invalid values in {label}")


def flame(path, *, fitted=False, canonical=False, need_offset=False):
    with np.load(file(path), allow_pickle=False) as params:
        if fitted or canonical or need_offset:
            array(params.get("shape"), (300,), f"{path} shape", "f")
        if canonical:
            return
        length = len(params["expr"]) if fitted else 1
        require(length > 0, f"No motion in {path}")
        for key, size in MOTION.items():
            array(params.get(key), (length, size), f"{path} {key}", "f")
        if need_offset:
            offset = params.get("static_offset")
            require(offset is not None and offset.ndim in (2, 3) and offset.shape[-1] == 3
                    and (offset.ndim == 2 or offset.shape[0] == 1) and offset.size
                    and offset.dtype.kind == "f" and np.isfinite(offset).all(), f"Missing or invalid static_offset in {path}")


def sequence(folder, *, decode=False):
    """Read one VHAP export and validate the fields consumed by *both* trainers."""
    from PIL import Image

    path = folder / "transforms.json"
    db = load(path)
    flame(folder / "canonical_flame_param.npz", canonical=True)
    times, cameras = db["timestep_indices"], db["camera_indices"]
    require(times and times == list(range(len(times))), f"Expected contiguous timesteps from 0 in {path}")
    require(len(set(cameras)) == len(cameras) >= 2, f"Need at least two unique cameras in {path}")
    seen = set()
    params = {}
    for frame in db["frames"]:
        time, camera = frame["timestep_index"], frame["camera_index"]
        require(0 <= time < len(times) and camera in cameras and (time, camera) not in seen,
                f"Invalid or repeated frame {(time, camera)} in {path}")
        seen.add((time, camera))
        pose = np.asarray(frame["transform_matrix"])
        array(pose, (4, 4), f"{path} transform_matrix")
        require(abs(np.linalg.det(pose)) > 1e-8, f"Singular camera pose in {path}")
        intrinsics = [frame[k] for k in ("fl_x", "fl_y", "cx", "cy")]
        require(all(math.isfinite(x) for x in intrinsics) and min(intrinsics[:2]) > 0,
                f"Invalid intrinsics in {path}")
        for key in ("file_path", "flame_param_path", "fg_mask_path"):
            if key == "fg_mask_path" and not frame.get(key):
                continue
            relative = Path(frame[key])
            require(not relative.is_absolute() and ".." not in relative.parts, f"Unsafe {key} in {path}")
            file(folder / relative)
        mesh = folder / frame["flame_param_path"]
        if time not in params:
            flame(mesh, need_offset=time == 0)
            params[time] = mesh
        require(params[time] == mesh, f"Views disagree on FLAME path at t={time} in {path}")
        rgb = folder / frame["file_path"]
        with Image.open(rgb) as image:
            require(image.format == "PNG" and image.mode in ("RGB", "RGBA")
                    and rgb.suffix == ".png", f"Expected RGB or RGBA PNG at {rgb}")
            width, height = frame.get("w", image.width), frame.get("h", image.height)
            require(width > 0 and height > 0, f"Invalid calibration resolution at {rgb}")
            if decode:
                image.load()
            if frame.get("fg_mask_path"):
                with Image.open(folder / frame["fg_mask_path"]) as mask:
                    require(mask.size == image.size, f"Mask size mismatch at {rgb}")
                    if decode:
                        require(mask.convert("L").getextrema()[1] > 180, f"Empty foreground mask at {rgb}")
            else:
                require(image.mode == "RGBA", f"RGB image requires fg_mask_path at {rgb}")
                if decode:
                    require(image.getchannel("A").getextrema()[1] > 127, f"Empty alpha mask at {rgb}")
            fov = db.get("camera_angle_x", 2 * math.atan(width / (2 * frame["fl_x"])))
            frame.setdefault("camera_angle_x", fov)
            require(0 < frame["camera_angle_x"] < math.pi, f"Invalid horizontal FoV at {rgb}")
            # Write actual render dimensions and equivalent intrinsics to the GSA union only.
            for key in ("fl_x", "cx"):
                frame[key] *= image.width / width
            for key in ("fl_y", "cy"):
                frame[key] *= image.height / height
            frame["w"], frame["h"] = image.size
    require(len(seen) == len(times) * len(cameras), f"Incomplete camera coverage in {path}")
    require(any(IMAGE.fullmatch(str(Path(f["file_path"]))) for f in db["frames"]),
            f"No AR conditioning views in {folder}/images")
    return db


def describe_union(path, folders):
    """Fingerprint the source metadata, split lists and merged camera data."""
    files = [path / "canonical_flame_param.npz", *path.glob("transforms_*.json"),
             *path.glob("sequences_*.txt")]
    files.extend(folder / name for folder in folders
                 for name in ("transforms.json", "canonical_flame_param.npz"))
    return {f"{item.parent.name}/{item.name}": hashlib.sha256(file(item).read_bytes()).hexdigest()
            for item in sorted(files)}


def fit_output(folder):
    """The GSA RGB writer emits only float32 properties on one vertex element."""
    flame(folder / "flame_param.npz", fitted=True)
    path = file(folder / "point_cloud.ply")
    with path.open("rb") as stream:
        require(stream.readline().strip() == b"ply", f"Invalid PLY header in {path}")
        names = []
        fmt = count = None
        for line in stream:
            words = line.decode("ascii").split()
            if not words:
                continue
            if words[0] == "format":
                fmt = words[1]
            elif words[0] == "element":
                require(words[1] == "vertex" and count is None, f"Expected only vertices in {path}")
                count = int(words[2])
            elif words[0] == "property":
                require(words[1] in ("float", "float32"), f"Expected GSA float properties in {path}")
                names.append(words[2])
            elif words[0] == "end_header":
                break
        else:
            raise ValueError(f"Incomplete PLY header in {path}")
        require(count and count > 0 and {"x", "y", "z", "binding_0"} <= set(names)
                and sum(k.startswith("binding") for k in names) == 1 and len(set(names)) == len(names), f"Expected nonempty xyz and binding_0 in {path}")
        if fmt == "ascii":
            vertices = np.loadtxt(stream, ndmin=2)
        else:
            require(fmt in ("binary_little_endian", "binary_big_endian"), f"Unknown PLY format in {path}")
            vertices = np.fromfile(stream, dtype="<f4" if fmt == "binary_little_endian" else ">f4")
            require(vertices.size == count * len(names), f"Truncated or inconsistent PLY in {path}")
            vertices = vertices.reshape(count, len(names))
        array(vertices, (count, len(names)), path)
        binding = vertices[:, names.index("binding_0")]
        require(np.equal(binding, np.floor(binding)).all() and binding.min() >= 0 and binding.max() < 10144,
                f"Invalid FLAME face binding in {path}")


def ar_output(folder, source, legacy):
    """Only call on locally generated outputs. The historical point dict uses pickle."""
    meta = load(folder / "generation.json")
    require(meta["status"] == "complete" and meta["sample_id"] == folder.name and meta["checkpoint"]["strict_load"],
            f"Incomplete or mismatched AR output at {folder}")
    expected_mode = "original_gt_first_4000" if legacy else "explicit_npy"
    require(meta["prompt_mode"] == expected_mode, f"Wrong prompt mode at {folder}")
    require(meta["source_paths"] == {k: str(Path(v).resolve()) for k, v in source.items()},
            f"AR source mismatch at {folder}")
    count = meta["num_points"]
    require(count > 0 and meta["decoder_contract"]["valid"] and
            meta["decoder_contract"]["num_points"] == count, f"Invalid decoder contract at {folder}")
    params = meta["parameters"]
    require(params["n_discrete_size"] == 1024 and params["num_faces"] == 10144
            and meta["ar_feature_file"] == STEM + "_embed.npy", f"Unexpected AR configuration at {folder}")
    tokens = np.load(file(folder / (STEM + ".npy")), allow_pickle=False)
    array(tokens, (1, 4 * count + 4), f"{folder} tokens")
    require(tokens.dtype.kind in "iu" and (tokens[0, :4] == 11168).all(), f"Invalid BOS at {folder}")
    if legacy:
        prompt = tokens[:, :4000]
        require(meta["prompt_tokens"] == 4000 and not params["height_rollback"],
                f"Expected a 4000-token GT prompt without height rollback at {folder}")
    else:
        prefix, info = load_prefix_tokens("sequence_mean_floor.npy")
        prompt = np.concatenate((np.full(4, 11168), prefix))[None]
        require(meta["prefix"]["sha256"] == info["sha256"] == MEAN_FLOOR_SHA256
                and params["height_rollback"] and meta["prompt_tokens"] == prompt.shape[1],
                f"Expected unchanged mean-floor prefix and height rollback at {folder}")
    groups = tokens[0, 4:].reshape(count, 4)
    features = np.load(file(folder / meta["ar_feature_file"]), mmap_mode="r", allow_pickle=False)
    require(features.shape == (1, 4 * count + 3, 1024) and features.dtype == np.float32,
            f"Misaligned features in {folder}")
    contract = validate_fixed_output(tokens, features.shape, prompt, params["max_new_tokens"], meta["generation"])
    require(contract == meta["decoder_contract"] and contract["new_points"] > 0,
            f"Expected newly generated points and matching decoder contract in {folder}")
    points = np.load(file(folder / "new_point_data.npy"), allow_pickle=True).item()
    array(points["xyz"], (count, 3), f"{folder} xyz", "f")
    array(points["binding"], (count,), f"{folder} binding", "iu")
    lower, upper = (np.asarray(params[key], dtype=np.float32) for key in ("global_min", "global_max"))
    xyz = groups[:, :3] / 1023 * (upper - lower) + lower
    require(np.array_equal(groups[:, 3] - 1024, points["binding"])
            and np.allclose(xyz, points["xyz"], rtol=1e-6, atol=1e-7),
            f"AR tokens and geometry disagree in {folder}")
    for start in range(0, features.shape[1], 4096):
        require(np.isfinite(features[0, start:start + 4096]).all(), f"Non-finite features in {folder}")
    with np.load(file(folder / "gs_interp.npz"), allow_pickle=False) as interp:
        weights = interp["my_lbs_weights"]
        array(weights, (count, 5), f"{folder} weights", "f")
        require(weights.min() >= -1e-6 and weights.max() <= 1 + 1e-6 and
                np.max(np.abs(weights.sum(-1) - 1)) < 2e-6, f"Invalid FLAME weights in {folder}")
        array(interp["my_shapedirs_up"], (count, 3, 400), f"{folder} shapedirs", "f")
    return meta
