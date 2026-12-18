"""CPU coverage for the Pixel3DMM portrait interface."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from inference import inputs
from scripts import fit_pixel3dmm as pixel


class PortraitTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def test_landmark_order(self):
        table = {}
        for name, dims in (("static", (53,)), ("dynamic", (79, 17))):
            table[name + "_lmk_faces_idx"] = np.arange(np.prod(dims)).reshape(dims)
            table[name + "_lmk_bary_coords"] = np.zeros(dims + (3,))
        out = pixel.landmark_table(table)
        np.testing.assert_array_equal(out["static_lmk_faces_idx"], np.arange(51))
        self.assertEqual(out["static_lmk_bary_coords"].shape, (51, 3))
        self.assertEqual(out["dynamic_lmk_bary_coords"].shape, (79, 17, 3))
        table["dynamic_lmk_faces_idx"] = np.zeros((17, 79))
        with self.assertRaises(ValueError):
            pixel.landmark_table(table)

    def test_image_and_shape_roundtrip(self):
        image = self.work / "head.png"
        original = Image.new("RGBA", (40, 31), (40, 50, 60, 255))
        original.putpixel((0, 0), (90, 80, 70, 0))
        original.save(image)
        pixel.stage_image(image, self.work)
        with Image.open(self.work / "input/portrait.png") as im:
            self.assertEqual(im.mode, "RGB")
            self.assertEqual(im.getpixel((0, 0)), (255, 255, 255))
        (self.work / "fit.mp4").write_bytes(b"diagnostic")
        (self.work / "flame2023.pkl").write_bytes(b"model")
        (self.work / "configs").mkdir()
        (self.work / "configs/tracking.yaml").write_text("test")
        out = self.work / "result"
        v = np.linspace(-1, 1, 300)[None, :]
        pixel.export(self.work, out, v, self.work, self.work, {"count": 68})
        with Image.open(out / "portrait.png") as im:
            np.testing.assert_array_equal(np.asarray(im), np.asarray(original))
        paths = inputs(out / "portrait.png", None)
        with np.load(paths["flame_path"], allow_pickle=False) as npz:
            self.assertEqual(npz.files, ["shape"])
            self.assertEqual(npz["shape"].dtype, np.float32)
            np.testing.assert_array_equal(npz["shape"], v[0].astype(np.float32))
        report = json.loads((out / "identity.json").read_text())
        for name, expected in report["files_sha256"].items():
            pixel.verify(out / name, expected)

    def test_existing_directory_is_protected(self):
        old = self.work / "canonical_flame_param.npz"
        old.write_bytes(b"previous fit")
        with patch("sys.argv", ["fit", "--output", str(self.work), "--image", "head.jpg",
                                "--pixel3dmm-root", "external"]), patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                pixel.main()
        self.assertEqual(old.read_bytes(), b"previous fit")

    def test_invalid_fit_never_exported(self):
        for a in (np.zeros(300), np.full(300, np.inf), np.full(300, np.nan),
                  np.ones(299), np.ones((2, 300)), np.ones(300, int)):
            with self.subTest(shape=a.shape), self.assertRaises(ValueError):
                pixel.identity(a)

    def test_weights_filter_retains_unexpected_tensors(self):
        cfg = SimpleNamespace(model=SimpleNamespace(prediction_type=["normals"], use_uv_enc=False))
        model = SimpleNamespace(cfg=cfg, net=SimpleNamespace(dir_norm_uv=1, uv_enc_mlp=2))
        state = {"net.layer": 0, "net.unknown": 1, "flame.x": 2, "net_cam.x": 3}
        with self.assertRaises(ValueError):
            pixel.predictor_state(model, state, "uv_map")
        cfg.model.use_uv_enc = True
        with self.assertRaises(ValueError):
            pixel.predictor_state(model, state, "normals")
        cfg.model.use_uv_enc = False
        self.assertEqual(pixel.predictor_state(model, state, "normals"),
                         {"net.layer": 0, "net.unknown": 1})
        self.assertFalse(hasattr(model.net, "uv_enc_mlp"))

    def test_no_face_rejected(self):
        for sub in ("cropped", "PIPnet_landmarks", "seg_og"):
            (self.work / sub).mkdir()
        Image.new("RGB", (512, 512), "white").save(self.work / "cropped/00000.jpg")
        np.save(self.work / "PIPnet_landmarks/00000.npy", np.linspace(.1, .9, 196).reshape(98, 2))
        Image.new("L", (512, 512)).save(self.work / "seg_og/00000.png")
        with self.assertRaisesRegex(ValueError, "No face"):
            pixel.check_face(self.work)

    def test_hash_mismatch_rejected(self):
        file = self.work / "checkpoint"
        file.write_bytes(b"bad download")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            pixel.verify(file, "0" * 64)


if __name__ == "__main__":
    unittest.main()
