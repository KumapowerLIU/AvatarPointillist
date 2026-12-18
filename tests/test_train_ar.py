"""AR training regression tests. The optional asset test runs strictly on CPU."""

from contextlib import contextmanager
from importlib.util import find_spec
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import train_ar

HAS_TORCH = find_spec("torch") is not None
HAS_TRAIN = HAS_TORCH and all(find_spec(name) for name in (
    "accelerate", "timm", "x_transformers", "omegaconf", "einx", "loguru",
))


@contextmanager
def chdir(path):
    original = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(original)


def write_manifest(folder):
    fits = folder / "fits"
    fits.mkdir()
    for name in ("point_cloud.ply", "flame_param.npz"):
        (fits / name).touch()
    union = folder / "tracked" / "UNION"
    union.mkdir(parents=True)
    (union / "sequences_trainval.txt").write_text("FREE\n")
    images = union.parent / "FREE" / "images"
    images.mkdir(parents=True)
    (images / "00022_06.png").touch()
    path = folder / "ar.json"
    path.write_text(json.dumps({"a": {"base_path": "fits", "img_path": "tracked/UNION"}}))
    return path


@unittest.skipUnless(HAS_TORCH, "requires torch")
class DatasetTests(unittest.TestCase):
    def test_manifest_versions_and_sparse_views(self):
        from avatarpointillist.argeometry.dataset.datasetgpt import load_manifest, choose_image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = write_manifest(root)
            original = json.loads(path.read_text())
            record = load_manifest("ar.json", root)
            self.assertEqual(record["a"]["base_path"], root / "fits")
            path.write_text(json.dumps([original]))
            self.assertEqual(record, load_manifest(path, root))
            selected = choose_image(record["a"]["img_path"], np.random.default_rng(3))
            self.assertEqual(selected.name, "00022_06.png")
            extra = selected.with_name("00024_02.png")
            extra.touch()
            (selected.parents[1] / "transforms.json").write_text(json.dumps({
                "frames": [{"file_path": "images/00022_06.png"}]
            }))
            self.assertEqual(choose_image(record["a"]["img_path"], np.random.default_rng(1)), selected)
            (selected.parents[1] / "transforms.json").unlink()
            extra.unlink()
            selected.unlink()
            with self.assertRaises(FileNotFoundError):
                choose_image(record["a"]["img_path"], np.random.default_rng(3))
            for bad in ({}, [], [original, original], {"x": {"base_path": "fits"}}):
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    load_manifest(path, root)
            path.write_text('{"a": {}, "a": {}}')
            with self.assertRaisesRegex(ValueError, "Duplicate manifest"):
                load_manifest(path, root)
            path.write_text(json.dumps(original))
            (root / "fits/point_cloud.ply").unlink()
            with self.assertRaises(FileNotFoundError):
                load_manifest(path, root)

    @unittest.skipUnless(find_spec("plyfile"), "requires plyfile")
    def test_malformed_bindings(self):
        from plyfile import PlyElement, PlyData
        from avatarpointillist.argeometry.dataset.datasetgpt import load_points
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.ply"
            for value in (1.2, -1, 10144, np.nan, np.inf):
                vertex = np.array([(0., 0., 0., value)],
                                  dtype=[(k, "f4") for k in ("x", "y", "z", "binding_0")])
                PlyData([PlyElement.describe(vertex, "vertex")]).write(str(path))
                with self.assertRaises(ValueError):
                    load_points(path, 10144)

    @unittest.skipUnless(find_spec("omegaconf"), "requires OmegaConf")
    def test_repository_relative_paths_and_worker_guard(self):
        from omegaconf import OmegaConf
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            path = write_manifest(Path(tmp))
            args = train_ar.parse_config(["--manifest", str(path)])
            self.assertEqual(Path(args.dino_path), (train_ar.ROOT / "pretrain_model/dinov2-base").resolve())
            inference = OmegaConf.load(train_ar.ROOT / "configs/inference_ar.yaml")
            for name in ("global_min", "global_max", "n_discrete_size", "num_faces", "n_sample_points"):
                self.assertEqual(getattr(args, name), inference[name])
            for name in ("face_npy_path", "index_npy_path", "dino_path",
                         "point_encoder_ckpt_path", "flame_base_path"):
                self.assertEqual(Path(getattr(args, name)), train_ar.repo_path(inference[name]))
            cfg = OmegaConf.load(train_ar.ROOT / "configs/train_ar.yaml")
            cfg.num_workers = 2
            OmegaConf.save(cfg, "bad.yaml")
            with self.assertRaisesRegex(ValueError, "num_workers"):
                train_ar.parse_config(["--config", str(Path(tmp) / "bad.yaml"), "--manifest", str(path)])
            with self.assertRaises(FileNotFoundError):
                train_ar.parse_config(["--manifest", str(path), "--resume", str(Path(tmp) / "missing")])


@unittest.skipUnless(HAS_TRAIN, "requires the AR training dependencies")
class ARTrainerTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        manifest = write_manifest(self.folder)
        self.args = train_ar.parse_config(["--manifest", str(manifest)])
        self.args.precision = "no"
        self.args.num_faces = 12
        self.args.n_discrete_size = 8
        self.args.window_size = 16
        self.args.gradient_accumulation_steps = 2
        self.args.batchsize_per_gpu = 2
        self.args.max_epoch = 3
        self.args.base_lr = 0.01
        self.args.save_every = 3
        self.args.mask_prob = 0.25
        self.data = [
            {"dino_img": torch.full((257, 8), i / 7), "pc_normal": np.full((257, 8), 0.25, np.float32),
             "sequence": np.array([20] * 4 + [i, 1, 2, 8] * (i % 2 + 1) + [21] * 4)}
            for i in range(5)
        ]

    def model(self):
        return train_ar.create_ar_model(
            self.args, dim=16, depth=1, heads=1, cond_dim=8, flash=False,
        )

    def test_padding_is_excluded_from_cross_entropy(self):
        import torch
        self.args.mask_prob = 0
        model = self.model().eval()
        batch = train_ar.collate_fn(self.data[:2])
        tokens = batch["sequences"]
        self.assertTrue((tokens[0, 12:] == -100).all())
        with torch.no_grad():
            def loss(index):
                return model(tokens[index], face_features=batch["dino_imgs"][index],
                             pc_feature=batch["pc_normals"][index],
                             shape_latents=batch["pc_normals"][index, 1:])
            actual = loss(slice(None))
            # Compare against independently computed unpadded losses.
            short = model(tokens[:1, :12], face_features=batch["dino_imgs"][:1],
                          pc_feature=batch["pc_normals"][:1], shape_latents=batch["pc_normals"][:1, 1:])
            expected = (short * 11 + loss(slice(1, 2)) * 15) / 26
            torch.testing.assert_close(actual, expected)

    def run_training(self, dest, stop=None, resume=None):
        from types import SimpleNamespace
        import torch
        from accelerate import Accelerator, DataLoaderConfiguration
        from avatarpointillist.argeometry.engine import do_train

        class ImageFeatures(torch.nn.Module):
            def forward(self, features):
                return SimpleNamespace(last_hidden_state=features)

        class PointFeatures(torch.nn.Module):
            def encode_latents(self, points):
                return points

            def to_shape_latents(self, latents):
                return latents

        torch.manual_seed(43 if not resume else 90)
        args = self.args
        args.checkpoint_dir = self.folder / dest
        args.max_steps, args.resume = stop, resume
        accelerator = Accelerator(
            cpu=True, mixed_precision="no", gradient_accumulation_steps=args.gradient_accumulation_steps,
            dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=args.seed),
        )
        model = self.model()
        before = model.cond_proj.weight.detach().clone()
        step = do_train(args, model, ImageFeatures(), PointFeatures(),
                        train_ar.create_dataloader(self.data, args), accelerator)
        self.assertFalse(torch.equal(model.cond_proj.weight, before))
        return args.checkpoint_dir / f"checkpoint_{step}.pth"

    def test_optimizer_resume_matches_uninterrupted_training(self):
        import torch
        expected_path = self.run_training("reference")
        self.assertEqual(expected_path.name, "checkpoint_6.pth")
        checkpoint = self.run_training("split", stop=3)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.assertEqual((saved["epoch"], saved["next_batch"], saved["global_step"]), (1, 2, 3))
        self.assertTrue(saved["optimizer"]["state"])
        self.assertEqual(saved["scheduler"]["last_epoch"], 3)
        self.assertEqual(saved["scheduler"]["total_steps"], 6)
        result = torch.load(self.run_training("split", resume=checkpoint), weights_only=True)
        expected = torch.load(expected_path, weights_only=True)
        self.model().load_state_dict(result["model"], strict=True)
        self.assertEqual(result["scheduler"], expected["scheduler"])
        for key in ("model", "optimizer", "epoch", "next_batch", "global_step"):
            torch.testing.assert_close(result[key], expected[key], rtol=0, atol=0)

    def test_bad_checkpoint_never_restarts_from_zero(self):
        import torch
        checkpoint = self.run_training("short", stop=1)
        saved = torch.load(checkpoint, weights_only=True)
        saved["global_step"] = 2
        torch.save(saved, checkpoint)
        with self.assertRaisesRegex(ValueError, "global_step"):
            self.run_training("bad", resume=checkpoint)
        self.assertFalse((self.folder / "bad").exists())
        self.args.max_epoch += 1
        with self.assertRaisesRegex(ValueError, "max_epoch"):
            self.run_training("new-schedule", resume=checkpoint)


@unittest.skipUnless(os.getenv("AP_AR_ASSET_ROOT"), "set AP_AR_ASSET_ROOT for the CPU asset test")
class AssetTests(unittest.TestCase):
    def test_flame_and_frozen_encoders_to_ar_update(self):
        import torch
        from accelerate import Accelerator
        from PIL import Image
        from omegaconf import OmegaConf
        from plyfile import PlyElement, PlyData
        from avatarpointillist.argeometry.dataset.datasetgpt import DataHeadARGPT
        from avatarpointillist.argeometry.engine import do_train

        assets = Path(os.environ["AP_AR_ASSET_ROOT"]).resolve()
        self.assertFalse(torch.cuda.is_available(), "Run with CUDA_VISIBLE_DEVICES=''")
        with tempfile.TemporaryDirectory() as tmp, chdir(train_ar.ROOT):
            root = Path(tmp)
            manifest = write_manifest(root)
            manifest.write_text(json.dumps({"sample": {
                "base_path": str(root / "fits"), "img_path": str(root / "tracked/UNION"),
            }}))
            Image.new("RGBA", (64, 80), (172, 77, 92, 123)).save(
                root / "tracked/FREE/images/00022_06.png")
            vertex = np.array([(0., 0., 0., 5), (0.01, -0.04, 0.02, 23)],
                              dtype=[(k, "f4") for k in ("x", "y", "z", "binding_0")])
            PlyData([PlyElement.describe(vertex, "vertex")]).write(str(root / "fits/point_cloud.ply"))
            np.savez(root / "fits/flame_param.npz", shape=np.zeros(300, np.float32))
            args = train_ar.parse_config(["--manifest", str(manifest), "--max-steps", "1",
                                          "--checkpoint-dir", str(root / "out")])
            cfg = OmegaConf.load(train_ar.ROOT / "configs/train_ar.yaml")
            for field in ("dino_path", "point_encoder_ckpt_path", "flame_base_path"):
                setattr(args, field, str((assets / cfg[field]).resolve()))
            args.precision = "no"
            accelerator = Accelerator(cpu=True, mixed_precision="no")
            data = DataHeadARGPT(args, device=accelerator.device)
            example = data[0]
            self.assertEqual(example["sequence"].shape, (16,))
            np.testing.assert_array_equal(example["sequence"][:4], [11168] * 4)
            np.testing.assert_array_equal(example["sequence"][-4:], [11169] * 4)
            self.assertEqual(set(example["sequence"][7:-4:4]), {1029, 1047})
            self.assertEqual(example["pc_normal"].shape, (8192, 6))
            model = train_ar.create_ar_model(args, dim=16, depth=1, heads=1, flash=False)
            dino, shape = train_ar.load_conditioners(args)
            before = model.cond_proj.weight.detach().clone()
            step = do_train(args, model, dino, shape, train_ar.create_dataloader(data, args), accelerator)
            self.assertEqual(step, 1)
            self.assertFalse(torch.equal(before, model.cond_proj.weight))
            self.assertTrue(torch.isfinite(model.cond_proj.weight).all())
            for encoder in (dino, shape):
                self.assertFalse(encoder.training)
                self.assertFalse(any(p.requires_grad or p.grad is not None for p in encoder.parameters()))


if __name__ == "__main__":
    unittest.main()
