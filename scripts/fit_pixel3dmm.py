"""Fit one portrait with an external Pixel3DMM checkout and the AP FLAME basis."""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
FLAME = Path("toy_data/flame/flame_assets/flame")
PIPNET = "src/pixel3dmm/preprocessing/PIPNet"
WEIGHTS = {
    "pretrained_weights/uv.ckpt": "dff9d73feec47914b704759f57ebffb8c58d2aef550b426013fe31eae21707b8",
    "pretrained_weights/normals.ckpt": "e856799d55db54c7537c8ee3c5a4938c13cc0b24082ce7e4e7f35f0d0f0e28da",
    f"{PIPNET}/FaceBoxesV2/weights/FaceBoxesV2.pth":
        "aae07fec4b62ac655508c06336662538803407852312ca5009fd93fb487d8cd7",
    f"{PIPNET}/snapshots/WFLW/pip_32_16_60_r18_l2_l1_10_1_nb10/epoch59.pth":
        "44002daaf3187e6e4b99e0fd9a52f60ffa05e06ec5df3721ace950fd2f2cc120",
}
HUB_WEIGHTS = {
    "face_parsing.farl.celebm.main_ema_181500_jit.pt":
        "bbc1f0e9f68c80eb83a0b23f33850d1e10f2ec1eda96884112d111c2c1f15c79",
    "mobilenet0.25_Final.pth": "2979b33ffafda5d74b6948cd7a5b9a7a62f62b949cef24e95fd15d2883a65220",
    "resnet18-f37072fd.pth": "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
}
STEPS = 800


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA256 mismatch for {path}")


def check_assets(root, assets):
    hashes = json.loads((PROJECT / "configs/model_sha256.json").read_text())
    for name in ("flame2023.pkl", "landmark_embedding_with_eyes.npy", "FLAME_masks.pkl"):
        verify(assets / name, hashes[str(FLAME / name)])
    # Pixel3DMM's UV indices must refer to the exact same topology.
    verify(root / "assets/head_template.obj", hashes[str(FLAME / "head_template_mesh.obj")])
    verify(root / "configs/base.yaml", "d3d63ca4449c862d25c4feb6150381ba26756511d2178dade97214deb4b48eaf")
    verify(root / "configs/tracking.yaml", "d24b3617f7bec6f6f8d5624b0b224d42c4c3f5b3a5337c7c459af91043b0897a")
    for name, expected in WEIGHTS.items():
        verify(root / name, expected)


def landmark_table(source):
    table = {}
    for kind, size in (("static", (53,)), ("dynamic", (79, 17))):
        for field, dims in (("faces_idx", ()), ("bary_coords", (3,))):
            key = f"{kind}_lmk_{field}"
            arr = np.asarray(source[key])
            if arr.shape != size + dims or not np.isfinite(arr).all():
                raise ValueError(f"Unexpected landmark table {key}")
            # AP appends two iris centers to the standard 51 inner landmarks.
            table[key] = arr[:51] if kind == "static" else arr
    return table


def stage_flame(assets, target):
    # The name is hardcoded by the upstream explicit-jaw loader. Keep all
    # compatibility paths private to this run, never edit either asset tree.
    model = target / "FLAME2020"
    (model / "FLAME_masks").mkdir(parents=True)
    (model / "generic_model.pkl").symlink_to(assets / "flame2023.pkl")
    (model / "FLAME_masks/FLAME_masks.pkl").symlink_to(assets / "FLAME_masks.pkl")
    source = np.load(assets / "landmark_embedding_with_eyes.npy",
                     allow_pickle=True, encoding="latin1").item()
    np.save(model / "landmark_embedding.npy", landmark_table(source))


def stage_image(image, work=None):
    with Image.open(image) as im:
        if im.mode not in ("RGB", "RGBA") or getattr(im, "n_frames", 1) != 1:
            raise ValueError("Expected one RGB or RGBA portrait")
        if work is None:
            im.load()
            return
        im.save(work / "portrait.png")
        rgb = Image.new("RGB", im.size, "white")
        rgb.paste(im, mask=im.getchannel("A") if im.mode == "RGBA" else None)
        (work / "input").mkdir()
        rgb.save(work / "input/portrait.png")


def configure(root, work):
    paths = [str(root / "src"), str(root / "src/pixel3dmm/preprocessing/facer")]
    sys.path[:0] = paths
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    os.environ.update(
        PYTHONPATH=os.pathsep.join(paths),
        PIXEL3DMM_CODE_BASE=str(root),
        PIXEL3DMM_PREPROCESSED_DATA=str(work / "preprocessed"),
        PIXEL3DMM_TRACKING_OUTPUT=str(work / "tracking") + "/",
        TORCHDYNAMO_DISABLE="1", WANDB_MODE="disabled", MPLBACKEND="Agg",
    )


def check_face(folder):
    with Image.open(folder / "cropped/00000.jpg") as im:
        if im.size != (512, 512):
            raise ValueError("Unexpected Pixel3DMM crop")
    points = np.load(folder / "PIPnet_landmarks/00000.npy", allow_pickle=False)
    if points.shape != (98, 2) or not np.isfinite(points).all() or (np.ptp(points, axis=0) == 0).any():
        raise ValueError("Invalid PIPNet landmarks")
    with Image.open(folder / "seg_og/00000.png") as im:
        labels = np.asarray(im)
    if labels.ndim == 3:
        labels = labels[..., 0]
    if labels.shape != (512, 512) or not (labels == 2).any():
        raise ValueError("No face in Pixel3DMM segmentation")


def preprocess(root, work):
    for name, option, value in (
        ("run_cropping", "--video-or-images-path", str(work / "input/portrait.png")),
        ("run_facer_segmentation", "--video-name", "portrait"),
    ):
        subprocess.run([sys.executable, f"scripts/{name}.py", option, value],
                       cwd=root, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    check_face(work / "preprocessed/portrait")


def predictor_state(model, state, task):
    # The public checkpoints include training-only FLAME buffers and a
    # separate camera predictor. Single-image map inference uses model.net.
    if list(model.cfg.model.prediction_type) != [task]:
        raise ValueError(f"Wrong prediction head for {task}")
    if model.cfg.model.use_uv_enc:
        raise ValueError("Unexpected dependency on an input UV map")
    if task == "normals":
        # The normals checkpoint predates two modules which only run when
        # use_uv_enc=True. Remove them so no random weights survive loading.
        del model.net.dir_norm_uv
        del model.net.uv_enc_mlp
    excluded = ("flame.", "flame_generic.", "flame2020.", "net_cam.")
    return {k: v for k, v in state.items() if not k.startswith(excluded)}


def load_predictor(system, path, task):
    import timm
    import torch

    # The two verified Lightning checkpoints already include their DINO
    # encoders. Avoid downloading and immediately replacing timm weights.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    create = timm.create_model

    def offline(*args, **kwargs):
        kwargs["pretrained"] = False
        return create(*args, **kwargs)

    with patch.object(timm, "create_model", offline):
        model = system(checkpoint["hyper_parameters"]["cfg"])
    state = predictor_state(model, checkpoint["state_dict"], task)
    model.load_state_dict(state, strict=True)
    print(f"{task}: loaded {len(state)} tensors", flush=True)
    return model.eval()


def predict(root, folder, task):
    from omegaconf import OmegaConf

    spec = importlib.util.spec_from_file_location("pixel_network", root / "scripts/network_inference.py")
    network = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(network)
    cfg = OmegaConf.load(root / "configs/base.yaml")
    cfg.video_name, cfg.model.prediction_type, cfg.viz_uv_mesh = "portrait", task, False
    system = network.p3dmm_system
    path = root / "pretrained_weights" / ("uv.ckpt" if task == "uv_map" else "normals.ckpt")

    def load(filename, **kwargs):
        if Path(filename).resolve() != path.resolve():
            raise ValueError(f"Unexpected Pixel3DMM checkpoint {filename}")
        return load_predictor(system, path, task)

    # Preserve upstream mirror averaging, coordinate conventions and encoding.
    network.p3dmm_system = SimpleNamespace(load_from_checkpoint=load)
    network.main(cfg)
    with Image.open(folder / f"p3dmm/{task}/00000.png") as im:
        data = np.asarray(im)
    if data.shape != (512, 512, 3) or (np.ptp(data[..., :2], axis=(0, 1)) == 0).any():
        raise ValueError(f"Invalid Pixel3DMM {task} prediction")


def identity(shape):
    shape = np.asarray(shape)
    if shape.shape not in ((1, 300), (300,)) or shape.dtype.kind != "f":
        raise ValueError("Expected one 300-dimensional FLAME identity")
    vector = np.ascontiguousarray(shape.reshape(300), dtype=np.float32)
    if not np.isfinite(vector).all() or not vector.any():
        raise ValueError("Non-finite or unchanged neutral identity")
    return vector


def landmark_errors(tracker):
    """Measure agreement with the same detections used in the fit, in crop pixels."""
    import torch
    from pixel3dmm.tracking.tracker import project_points_screen_space
    from pixel3dmm.utils.utils_3d import matrix_to_rotation_6d, rotation_6d_to_matrix

    with torch.no_grad():
        batch = tracker.read_data(timestep=0)
        _, target, valid = tracker.parse_landmarks(batch)
        rotation = rotation_6d_to_matrix(tracker.R.weight)
        _, landmarks, *_ = tracker.flame(
            cameras=torch.inverse(tracker.R_base[0]),
            shape_params=tracker.shape,
            expression_params=tracker.exp.weight,
            eye_pose_params=tracker.eyes.weight,
            jaw_pose_params=tracker.jaw.weight,
            neck_pose_params=tracker.neck.weight,
            eyelid_params=tracker.eyelids.weight,
            rot_params_lmk_shift=matrix_to_rotation_6d(torch.inverse(rotation)),
        )
        world = landmarks @ rotation.transpose(1, 2) + tracker.t.weight[:, None, :]
        size = tracker.config.size
        xy = project_points_screen_space(world, tracker.focal_length, tracker.principal_point,
                                         tracker.R_base, tracker.t_base, size=size)[..., :2]
        errors = torch.linalg.vector_norm(xy - target, dim=-1)[valid.squeeze(-1)]
        if errors.numel() != 68 or not torch.isfinite(errors).all():
            raise ValueError("Invalid projected FLAME landmarks")
        err = errors.cpu().numpy()
        return {"crop_size": size, "count": len(err), "mean_px": float(err.mean()),
                "median_px": float(np.median(err)), "p95_px": float(np.percentile(err, 95))}


def fit(root, work):
    from omegaconf import OmegaConf
    from pixel3dmm import env_paths

    env_paths.FLAME_ASSETS = str(work / "flame")
    from pixel3dmm.tracking.tracker import Tracker

    cfg = OmegaConf.load(root / "configs/tracking.yaml")
    cfg.video_name, cfg.iters, cfg.ignore_mica = "portrait", STEPS, True
    cfg.use_flame2023 = False  # select the explicit-jaw loader, see stage_flame
    cfg.num_shape_params, cfg.num_exp_params = 300, 100
    cfg.early_exit, cfg.is_discontinuous, cfg.delete_preprocessing = False, False, False
    # The loader always reads a MICA file, even with ignore_mica enabled.
    neutral = work / "preprocessed/portrait/mica/00000"
    neutral.mkdir(parents=True)
    np.save(neutral / "identity.npy", np.zeros(300, dtype=np.float32))
    tracker = Tracker(cfg)
    if tracker.MAX_STEPS != 1 or tuple(tracker.flame.shapedirs.shape) != (5023, 3, 400):
        raise ValueError("Unexpected frame count or FLAME basis")
    tracker.run()
    frame = Path(tracker.checkpoint_folder) / "00000.frame"
    if tracker.global_step != STEPS or not frame.is_file():
        raise RuntimeError("Incomplete single-image optimization")
    shape = identity(tracker.shape.detach().cpu().numpy())
    shutil.copyfile(Path(tracker.output_folder) / "result.mp4", work / "fit.mp4")
    return shape, landmark_errors(tracker)


def export(work, output, shape, assets, root, errors):
    vector = identity(shape)
    (work / "ready").mkdir()
    ready = work / "ready"
    for name in ("portrait.png", "fit.mp4"):
        shutil.copyfile(work / name, ready / name)
    np.savez(ready / "canonical_flame_param.npz", shape=vector)
    report = {
        "method": "Pixel3DMM", "iterations": STEPS, "mica": False,
        "basis": "AvatarPointillist flame2023.pkl (explicit jaw)",
        "template_sha256": digest(assets / "flame2023.pkl"),
        "tracking_config_sha256": digest(root / "configs/tracking.yaml"),
        "weights_sha256": WEIGHTS, "hub_weights_sha256": HUB_WEIGHTS,
        "shape_l2": float(np.linalg.norm(vector)), "landmarks": errors,
        "files_sha256": {p.name: digest(p) for p in sorted(ready.iterdir())},
    }
    (ready / "identity.json").write_text(json.dumps(report, indent=2) + "\n")
    if output.exists():
        raise FileExistsError(output)
    ready.rename(output)


def check_hub_weights():
    import torch

    for name, expected in HUB_WEIGHTS.items():
        verify(Path(torch.hub.get_dir()) / "checkpoints" / name, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--pixel3dmm-root", type=Path, required=True)
    parser.add_argument("--flame-assets", type=Path, default=PROJECT / FLAME)
    parser.add_argument("--output", type=Path, required=True, help="New portrait directory")
    parser.add_argument("--check", action="store_true", help="Check inputs and assets on CPU without fitting")
    opts = parser.parse_args()
    root, assets = opts.pixel3dmm_root.resolve(), opts.flame_assets.resolve()
    output = opts.output.absolute()
    if output.exists() or output.is_symlink():
        parser.error(f"Refusing to replace {output}")
    if not shutil.which("ffmpeg"):
        parser.error("FFmpeg is required for the diagnostic frame")
    for name in ("run_cropping", "run_facer_segmentation", "network_inference"):
        if not (root / "scripts" / f"{name}.py").is_file():
            parser.error(f"Missing {name}.py in {root / 'scripts'}. See docs/pixel3dmm.md")
    check_assets(root, assets)
    if opts.check:
        stage_image(opts.image)
        check_hub_weights()
        print("Checked Pixel3DMM input and weights on CPU")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".pixel3dmm-") as tmp:
        work = Path(tmp)
        stage_image(opts.image, work)
        configure(root, work)
        import torch
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one CUDA device for fitting")
        check_hub_weights()
        torch.manual_seed(0)
        np.random.seed(0)
        stage_flame(assets, work / "flame")
        preprocess(root, work)
        for task in ("uv_map", "normals"):
            predict(root, work / "preprocessed/portrait", task)
            gc.collect()
            torch.cuda.empty_cache()
        shape, errors = fit(root, work)
        export(work, output, shape, assets, root, errors)
        print("Landmark reprojection error", errors)
    print(output / "canonical_flame_param.npz")


if __name__ == "__main__":
    main()
