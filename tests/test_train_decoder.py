"""CPU coverage for the decoder configuration, data, loss and resume path."""
import json
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "avatarpointillist"))

HAS_TRAIN = all(find_spec(name) for name in (
    "torch", "numpy", "PIL", "cv2", "accelerate", "omegaconf", "safetensors", "einops",
))
if HAS_TRAIN:
    import torch
    from safetensors.torch import load_file
    from gstransformer.datasets.mv_video_head import load_ar_export
    from gstransformer.runners import REGISTRY_RUNNERS
    from gstransformer.runners.train.lam import build_datasets, load_config
    from gstransformer.losses.decoder import DecoderLoss


def make_sample(root):
    """Create two tiny tracked identities, with different point counts."""
    import numpy as np
    from PIL import Image

    root = Path(root)
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    manifest = {}
    for identity, n in [("001", 16), ("002", 24)]:
        seq = root / "tracked" / identity / "TEST_1"
        seq.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(n)
        pts = root / "exports" / f"sample_{identity}"
        pts.mkdir(parents=True, exist_ok=True)
        manifest[f"sample_{identity}"] = {"base_path": str(pts.resolve())}
        xyz = rng.normal(0, .025, size=(n, 3)).astype(np.float32)
        np.save(pts / "new_point_data.npy", {"xyz": xyz, "binding": np.arange(n)})
        features = rng.normal(0, .02, size=(1, n * 4 + 3, 1024)).astype(np.float32)
        features[0, :, 0] = np.arange(n * 4 + 3)
        np.save(pts / "topk_1_topp_0.95_temp_0.0_embed.npy", features)
        lbs = np.zeros((n, 5), np.float32)
        lbs[:, 0] = 1.
        np.savez(pts / "gs_interp.npz", my_lbs_weights=lbs,
                 my_shapedirs_up=np.zeros((n, 3, 400), np.float32))
        np.savez(seq / "canonical_flame_param.npz", shape=np.zeros(300, np.float32))
        params = {"expr": 100, "rotation": 3, "neck_pose": 3, "jaw_pose": 3,
                  "eyes_pose": 6, "translation": 3}
        np.savez(seq / "motion.npz", **{k: np.zeros((1, dim), np.float32) for k, dim in params.items()})
        image = np.zeros((48, 64, 3), np.uint8)
        image[8:40, 16:48] = [185, 150, 50]
        Image.fromarray(image).save(seq / "frame.png")
        Image.fromarray((image[..., 0] > 0).astype(np.uint8) * 255).save(seq / "mask.png")
        pose = np.eye(4)
        pose[2, 3] = 1.
        frame = dict(file_path="frame.png", fg_mask_path="mask.png", flame_param_path="motion.npz",
                     cx=31.5, cy=24., fl_x=180., fl_y=180., transform_matrix=pose.tolist())
        (seq / "transforms.json").write_text(json.dumps({"frames": [frame]}))
    for name, values in {"gs": manifest, "train": ["001_TEST_1"], "val": ["002_TEST_1"]}.items():
        (root / "manifests" / f"decoder_{name}.json").write_text(json.dumps(values))


@unittest.skipUnless(HAS_TRAIN, "decoder training dependencies are unavailable")
class DecoderTrainingTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.cfg = load_config(ROOT / "configs" / "train_decoder.yaml", [
            "train.mixed_precision=no", "train.loss.perceptual_weight=0",
            "train.epochs=2", "train.accum_steps=2", "train.scheduler.warmup_steps=1",
            "data.dataset.sample_side_views=0", "data.dataset.source_image_res=56",
            "data.dataset.render_image_res=64", "data.loader.pin_memory=false",
        ])
        make_sample(self.root)
        data = self.cfg.data
        data.root_dirs = str(self.root / "tracked")
        for name in ("gs_dirs", "train_ids", "val_ids"):
            data[name] = str(self.root / "manifests" / Path(data[name]).name)
        self.points = self.root / "exports/sample_001"

    def test_config_and_registry(self):
        self.assertIn("train.lam", REGISTRY_RUNNERS)
        self.assertEqual(REGISTRY_RUNNERS["train.lam"].__name__, "LAMTrainer")
        self.assertIn("infer.lam", REGISTRY_RUNNERS)
        for override in ("train.batch_size=2", "model.use_binding_as_condion=false",
                         "model.use_ar_embedding_as_condition=false", "train.accum_steps=0"):
            with self.assertRaises(ValueError):
                load_config(ROOT / "configs/train_decoder.yaml", [override])

    def test_data_and_camera(self):
        train, val = build_datasets(self.cfg)
        self.assertEqual(train[0]["gs_xyz"].shape, (16, 3))
        sample = val[0]
        self.assertEqual(sample["gs_xyz"].shape, (24, 3))
        self.assertEqual(sample["ar_features"].shape, (96, 1024))
        self.assertEqual(sample["ar_features"][0, 0], 3)
        self.assertEqual(sample["ar_features"][-1, 0], 98)
        self.assertEqual(sample["source_rgbs"].shape, (1, 3, 56, 56))
        self.assertEqual(sample["render_image"].shape, (1, 3, 64, 64))
        self.assertEqual(sample["intrs"][0, 0, 2], 31.)
        self.assertEqual(sample["intrs"][0, 1, 2], 32.)
        self.assertTrue(torch.equal(sample["render_image"], val[0]["render_image"]))

    def test_bad_inputs(self):
        import numpy as np

        path = self.points / "topk_1_topp_0.95_temp_0.0_embed.npy"
        np.save(path, np.zeros((1, 4 * 16 + 4, 1024), np.float32))
        with self.assertRaisesRegex(ValueError, "001_TEST_1.*expected"):
            build_datasets(self.cfg)[0][0]
        self.cfg.data.val_ids = self.cfg.data.train_ids
        with self.assertRaisesRegex(ValueError, "identity overlap"):
            build_datasets(self.cfg)
        np.save(self.points / "new_point_data.npy",
                {"xyz": np.zeros((1, 3), np.float32), "binding": np.array([10144])})
        with self.assertRaisesRegex(ValueError, "binding"):
            load_ar_export(self.points)

    def test_loss_legacy_mode(self):
        train = self.cfg.train
        train.loss.ssim_weight = train.loss.offset_reg_weight = 0
        rgb = torch.full((1, 1, 3, 8, 8), .5, requires_grad=True)
        for double in (False, True):
            train.loss.legacy_double_pixel = double
            objective = DecoderLoss(train, "cpu")
            loss, _ = objective({"comp_rgb": rgb}, torch.zeros_like(rgb))
            self.assertAlmostEqual(loss.item(), .5 if double else .25)
            loss.backward()
            self.assertAlmostEqual(rgb.grad.sum().item(), 2. if double else 1., places=5)
            rgb.grad = None

    @unittest.skipUnless(find_spec("lpips") and find_spec("torchvision"), "LPIPS dependencies unavailable")
    def test_lpips_calibration(self):
        from gstransformer.losses.lpips.utils import get_state_dict
        from gstransformer.losses.lpips.networks import LinLayers

        linear = LinLayers([64, 192, 384, 256, 256])
        linear.load_state_dict(get_state_dict("alex"), strict=True)
        self.assertTrue(all(torch.isfinite(x).all() for x in linear.parameters()))

    def test_update_resume_and_safetensors(self):
        from types import SimpleNamespace
        from gstransformer.runners.train.base_trainer import Trainer

        # Keep the real data, optimizer, losses and training engine. Only the
        # high-memory transformer and CUDA rasterizer are replaced.
        class TinyDecoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Module()
                self.encoder.model = torch.nn.Identity()
                self.gain = torch.nn.Parameter(torch.tensor(.2))
                self.seen = []

            def forward(self, query_points, query_binding, image, ar_features, render_hw, **kw):
                self.seen.append((self.training, image.sum().item(), len(query_points[0])))
                self.assert_shapes(query_points, query_binding, ar_features)
                offset = query_points * self.gain
                b, v = kw["render_c2ws"].shape[:2]
                rgb = (self.gain * image.mean()).expand(b, v, 3, *render_hw)
                return {"comp_rgb": rgb, "cano_gs_lst": [SimpleNamespace(offset=offset[0])]}

            @staticmethod
            def assert_shapes(points, binding, features):
                assert tuple(points.shape[:2]) == tuple(binding.shape)
                assert features.shape[1] == points.shape[1] * 4

        # The final accumulation window has only one batch. Resume inside
        # epoch 1, including replay of the shuffling and sample augmentations.
        cfg = self.cfg
        cfg.val.every_steps = 1
        ids = ["001_TEST_1", "001_TEST_2", "001_TEST_3"]
        for uid in ids[1:]:
            (self.root / "tracked/001" / uid[4:]).symlink_to("TEST_1")
        Path(cfg.data.train_ids).write_text(json.dumps(ids))

        def run(dest, stop=None, resume=None):
            cfg.saver.output_dir = str(self.root / dest)
            cfg.train.max_steps = stop
            cfg.train.resume = str(resume) if resume else None
            engine = Trainer(cfg, cpu=True)
            model = TinyDecoder()
            try:
                engine.train(model, DecoderLoss(cfg.train, "cpu"), build_datasets(cfg))
            finally:
                engine.accelerator.end_training()
            return model, [value for mode, value, _ in model.seen if mode]

        full, sequence = run("full")
        part, prefix = run("resumed", stop=1)
        first = self.root / "resumed/step-00000001"
        self.assertNotEqual(part.gain.item(), torch.tensor(.2).item())
        self.assertEqual(json.loads((first / "progress.json").read_text())["batch"], 2)
        resumed, suffix = run("resumed", resume=first)
        self.assertEqual(len(sequence), 6)
        self.assertEqual(prefix + suffix, sequence)
        self.assertTrue(torch.equal(resumed.gain, full.gain))
        state = load_file(self.root / "resumed/step-00000004/model.safetensors")
        restored = TinyDecoder()
        restored.load_state_dict(state, strict=True)
        self.assertTrue(torch.equal(restored.gain, full.gain))

        _, late_prefix = run("late", stop=3)
        checkpoint = self.root / "late/step-00000003"
        late, late_suffix = run("late", resume=checkpoint)
        self.assertEqual(late_prefix + late_suffix, sequence)
        self.assertTrue(torch.equal(full.gain, late.gain))
        cursor = checkpoint / "progress.json"
        state = json.loads(cursor.read_text())
        state["batch"] = 1
        cursor.write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "checkpoint cursor"):
            run("invalid", resume=checkpoint)
        cfg.train.accum_steps = 3
        with self.assertRaisesRegex(ValueError, "incompatible"):
            run("incompatible", resume=checkpoint)
