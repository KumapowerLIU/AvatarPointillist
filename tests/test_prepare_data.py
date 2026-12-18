"""Small, local CPU fixtures for the format boundaries. No weights or CUDA needed."""
import ast
import contextlib
import io
import json
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from data_preparation import checks, pipeline
from data_preparation.fixture import write_sequence
from gaussian_avatar.combine_nerf_datasets import NeRFDatasetAssembler


def write_fit(folder):
    folder.mkdir(parents=True)
    motion = {k: np.zeros((2, n), dtype=np.float32) for k, n in checks.MOTION.items()}
    np.savez(folder / "flame_param.npz", shape=np.zeros(300, dtype=np.float32), **motion)
    with (folder / "point_cloud.ply").open("wb") as stream:
        stream.write(b"ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
                     b"property float x\nproperty float y\nproperty float z\nproperty float binding_0\nend_header\n")
        np.asarray([[1.2, 3, 4, 10143], [1, 3, 5, 0]], dtype="<f4").tofile(stream)


def write_export(folder, source, weights, config):
    folder.mkdir(parents=True)
    prefix, prefix_info = checks.load_prefix_tokens("sequence_mean_floor.npy")
    tokens = np.concatenate((np.full(4, 11168), prefix, [5, 6, 7, 1030]))[None]
    groups = tokens[0, 4:].reshape(-1, 4)
    n = len(groups)
    np.save(folder / (checks.STEM + ".npy"), tokens)
    np.save(folder / (checks.STEM + "_embed.npy"), np.zeros((1, n * 4 + 3, 1024), dtype="f4"))
    np.save(folder / "new_point_data.npy", {"xyz": groups[:, :3] / 1023, "binding": groups[:, 3] - 1024})
    np.savez(folder / "gs_interp.npz", my_lbs_weights=np.ones((n, 5), dtype="f4") / 5,
             my_shapedirs_up=np.zeros((n, 3, 400), dtype="f4"))
    generation = dict(actual_new_tokens=4, stop_reason="eos")
    contract = checks.validate_fixed_output(tokens, (1, 4 * n + 3, 1024), tokens[:, :1000], 120000, generation)
    meta = dict(sample_id=folder.name, status="complete", prompt_mode="explicit_npy",
                checkpoint=dict(strict_load=True), prompt_tokens=1000, generation=generation,
                prefix=prefix_info, source_paths={k: str(Path(v).resolve()) for k, v in source.items()},
                num_points=n, decoder_contract=contract,
                parameters=dict(height_rollback=True, fast_ar=False, n_discrete_size=1024, max_new_tokens=120000,
                                num_faces=10144, global_min=[0] * 3, global_max=[1] * 3),
                resolved_paths=dict(config_dir=str(config.resolve()), pretrained_weights=str(weights.resolve())),
                ar_feature_file=checks.STEM + "_embed.npy")
    (folder / "generation.json").write_text(json.dumps(meta))


class PreparationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="data fixture ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifests = self.root / "manifests"
        self.weights = self.root / "sample.pth"
        self.weights.write_bytes(b"placeholder")
        self.config = Path("configs/inference_ar.yaml")
        self.export_args = ["--weights", str(self.weights)]
        self.setup_subjects(("001", "076"))

    def setup_subjects(self, subjects):
        for sid in subjects:
            for name in ("EMO-1", "FREE"):
                write_sequence(self.root / "tracked" / sid / name)

    def cli(self, stage, *extra, fail=None):
        out, err = io.StringIO(), io.StringIO()
        args = [stage, "--data-root", str(self.root), *extra]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if fail is not None:
                with self.assertRaises(SystemExit) as context:
                    pipeline.main(args)
                self.assertNotEqual(context.exception.code, 0)
                self.assertIn(fail, err.getvalue())
            else:
                try:
                    pipeline.main(args)
                except SystemExit:
                    self.fail(err.getvalue())
        return out.getvalue()

    def indexed(self):
        self.cli("combine", "--division-mode", "last")
        for subject in pipeline.subjects(self.root / "tracked"):
            write_fit(pipeline.fit_dir(self.root, subject, 600000))
        self.cli("index-ar", "--val-subjects", "076")

    def exported(self):
        self.indexed()
        for key, row in pipeline.indexed_subjects(self.root).items():
            write_export(self.root / "ar_exports" / key, pipeline.source_paths(row, False),
                         self.weights, self.config)

    def test_pipeline(self):
        self.cli("validate", "--stage", "tracked")
        self.exported()
        self.cli("validate", "--stage", "ar")
        self.cli("export-ar", "--resume", *self.export_args)
        self.cli("index-decoder")
        self.cli("validate")
        union = self.root / "tracked/001/UNION"
        train = checks.load(union / "transforms_train.json")
        self.assertEqual(train["frames"][0]["file_path"], "../EMO-1/images/00000_02.png")
        self.assertEqual(train["camera_indices"], [2, 6])
        self.assertEqual(checks.load(union / "transforms_val.json")["camera_indices"], [8])
        self.assertEqual(checks.load(union / "transforms_test.json")["timestep_indices"], [1])
        self.assertEqual(list(checks.load(self.manifests / "ar_train.json")), ["sample_001"])
        self.assertEqual(checks.load(self.manifests / "decoder_train.json"), ["001_EMO-1", "001_FREE"])
        self.assertEqual(checks.load(self.manifests / "decoder_val.json"), ["076_EMO-1", "076_FREE"])
        self.assertEqual(len(checks.load(self.manifests / "decoder_gs.json")), 2)
        self.cli("index-ar", "--val-subjects", "001", fail="Refusing to overwrite")
        (self.manifests / "decoder_val.json").write_text('["001_FREE"]')
        self.cli("validate", fail="inconsistent manifest")

    def test_all_pending_subjects_enqueued_once_and_legacy_explicit(self):
        self.setup_subjects(f"{i:03d}" for i in range(2, 10))
        self.indexed()
        plan = self.cli("export-ar", "--dry-run")
        self.assertIn("Pending 10 subjects", plan)
        self.assertIn("--prefix_path sequence_mean_floor.npy", plan)
        self.assertIn("--max_length 120000", plan)
        short = self.cli("export-ar", "--dry-run", "--max-new-tokens", "16")
        self.assertIn("--max_length 16", short)
        self.cli("export-ar", "--max-new-tokens", "15", fail="divisible by four")
        self.assertFalse((self.root / "ar_exports").exists())
        self.assertIn("--legacy_gt_prefix", self.cli("export-ar", "--dry-run", "--legacy_gt_prefix"))
        rows = pipeline.indexed_subjects(self.root)
        source = pipeline.source_paths(rows["sample_001"], False)
        write_export(self.root / "ar_exports/sample_001", source, self.weights, self.config)

        def fake_run(command, *, cwd, check, env):
            self.assertEqual(env["AP_STABLE_INTERP"], "1")
            self.assertTrue(check)
            self.assertEqual(cwd, pipeline.ROOT)
            self.assertEqual(command[1], "test_ar.py")
            pending = checks.load(Path(command[command.index("--file_path_test") + 1]))
            self.assertEqual(set(pending), set(rows) - {"sample_001"})
            for key, item in pending.items():
                self.assertTrue(item["img_path"].endswith("EMO-1/images/00000_08.png"))
                self.assertNotIn("ply_path", item)
                write_export(self.root / "ar_exports" / key, item, self.weights, self.config)

        with patch.object(pipeline.subprocess, "run", side_effect=fake_run) as runner:
            self.cli("export-ar", "--resume", *self.export_args)
            self.cli("export-ar", "--resume", *self.export_args)
            runner.assert_called_once()
        self.cli("export-ar", "--resume", "--legacy_gt_prefix", *self.export_args, fail="Wrong prompt mode")

    def test_invalid_split_partial_fit_and_incomplete_export(self):
        self.cli("combine")
        self.cli("combine", fail="Refusing to replace")
        self.cli("combine", "--resume")
        plan = self.cli("fit", "--dry-run")
        self.assertEqual(plan.count("--use_rgb"), 2)
        self.assertIn("--save_iterations 600000", plan)
        self.cli("index-ar", "--val-subjects", "999", fail="Validation IDs")
        self.cli("index-ar", "--val-subjects", "076", "001", fail="Validation IDs")
        (self.root / "fits/001").mkdir(parents=True)
        self.cli("fit", "--dry-run", "--resume", fail="flame_param.npz")
        for subject in pipeline.subjects(self.root / "tracked"):
            write_fit(pipeline.fit_dir(self.root, subject, 600000))
        self.cli("index-ar", "--val-subjects", "076")
        (self.root / "ar_exports/sample_001").mkdir(parents=True)
        self.cli("export-ar", "--resume", fail="generation.json")
        self.cli("index-decoder", fail="generation.json")
        self.assertFalse((self.manifests / "decoder_gs.json").exists())

    def test_truncated_ply_fails_before_indexing(self):
        self.cli("combine")
        directory = self.root / "fits/001/point_cloud/iteration_600000"
        write_fit(directory)
        ply = directory / "point_cloud.ply"
        ply.write_bytes(ply.read_bytes()[:-4])
        self.cli("index-ar", "--val-subjects", "076", fail="Truncated")
        self.assertFalse(self.manifests.exists())

    def test_bad_shape_or_nonfinite_features(self):
        self.exported()
        path = self.root / "ar_exports/sample_001" / (checks.STEM + "_embed.npy")
        array = np.load(path)
        array[0, -1, -1] = np.nan
        np.save(path, array)
        self.cli("index-decoder", fail="Non-finite features")
        np.save(path, array[:, :-1])
        self.cli("index-decoder", fail="Misaligned features")
        self.assertFalse((self.manifests / "decoder_gs.json").exists())

    def test_invalid_sequence_does_not_publish_partial_union(self):
        subject = self.root / "tracked/001"
        with self.assertRaisesRegex(ValueError, "two distinct"):
            NeRFDatasetAssembler([subject / "FREE"], subject / "UNION")
        (subject / "FREE/images/00000_08.png").unlink()
        self.cli("combine", fail="00000_08.png")
        self.assertFalse((subject / "UNION").exists())

    def test_reject_stale_or_corrupted_union(self):
        self.cli("combine")
        path = self.root / "tracked/001/UNION/transforms_train.json"
        path.write_text("{}")
        self.cli("combine", "--resume", fail="Stale or corrupt")
        self.cli("fit", "--dry-run", fail="Stale or corrupt")

    def test_downsample_calibration_and_explicit_mask(self):
        seq = self.root / "tracked/001/EMO-1"
        path = seq / "transforms.json"
        data = checks.load(path)
        frame = data["frames"][0]
        frame.update(w=256, h=256, fl_x=340., fl_y=340., cx=128., cy=128.)
        Image.new("RGB", (128, 128), "white").save(seq / frame["file_path"])
        path.write_text(json.dumps(data))
        self.cli("validate", "--stage", "tracked", fail="requires fg_mask_path")
        frame["fg_mask_path"] = "mask.png"
        path.write_text(json.dumps(data))
        Image.new("L", (128, 128), 0).save(seq / "mask.png")
        self.cli("validate", "--stage", "tracked", fail="Empty foreground")
        Image.new("L", (128, 128), 255).save(seq / "mask.png")
        self.cli("validate", "--stage", "tracked")
        self.cli("combine", "--division-mode", "last")
        merged = checks.load(seq.parent / "UNION/transforms_train.json")["frames"][0]
        self.assertEqual((merged["w"], merged["cx"], merged["fl_x"]), (128, 64., 170.))
        self.assertEqual(merged["fg_mask_path"], "../EMO-1/mask.png")
        self.assertEqual(checks.load(path), data)

    def test_modified_point_binding_and_changed_export_limit(self):
        self.exported()
        self.cli("export-ar", "--resume", *self.export_args, "--max-new-tokens", "16",
                 fail="Export settings changed")
        path = self.root / "ar_exports/sample_076/new_point_data.npy"
        points = np.load(path, allow_pickle=True).item()
        points["binding"][-1] += 1
        np.save(path, points)
        self.cli("index-decoder", fail="tokens and geometry disagree")

    def test_gsa_rgb_checkpoint_order(self):
        # Run the actual capture and restore methods with a CPU optimizer stand-in.
        path = pipeline.GSA / "scene/gaussian_model.py"
        tree = ast.parse(path.read_text())
        cls = next(node for node in tree.body
                   if isinstance(node, ast.ClassDef) and node.name == "GaussianModelRGBNewBinding")
        methods = [node for node in cls.body if isinstance(node, ast.FunctionDef)
                   and node.name in ("capture", "restore")]
        namespace = {}
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), namespace)
        fields = ("active_sh_degree", "_xyz", "_scaling", "_rotation", "_opacity", "binding",
                  "binding_counter", "max_radii2D", "xyz_gradient_accum", "denom", "spatial_lr_scale", "_rgb")
        source = SimpleNamespace(**{key: i for i, key in enumerate(fields)})
        source.optimizer = SimpleNamespace(state_dict=lambda: {"step": 1})
        saved = namespace["capture"](source)
        state = {}
        restored = SimpleNamespace(training_setup=lambda _: None, optimizer=SimpleNamespace(load_state_dict=state.update))
        namespace["restore"](restored, saved, None)
        self.assertEqual(state, {"step": 1})
        for key in fields:
            self.assertEqual(getattr(source, key), getattr(restored, key))

    @unittest.skipUnless(all(find_spec(x) for x in ("torch", "cv2", "plyfile", "omegaconf")),
                         "training dependencies required")
    def test_training_loaders_consume_generated_manifests(self):
        from omegaconf import OmegaConf
        from avatarpointillist.argeometry.dataset.datasetgpt import load_manifest, choose_image, load_points
        from avatarpointillist.gstransformer.datasets import MV_VideoHeadDataset

        self.exported()
        self.cli("index-decoder")
        config = OmegaConf.load("configs/train_decoder.yaml").data
        config.root_dirs = str(self.root / "tracked")
        config.gs_dirs = str(self.manifests / "decoder_gs.json")
        config.dataset.render_image_res = 32
        config.dataset.source_image_res = 28
        config.dataset.sample_side_views = 1
        for split in ("train", "val"):
            record = next(iter(load_manifest(self.manifests / f"ar_{split}.json").values()))
            points, binding = load_points(record["base_path"] / "point_cloud.ply", 10144)
            self.assertEqual(points.shape, (2, 3))
            self.assertEqual(binding.tolist(), [10143, 0])
            self.assertTrue(choose_image(record["img_path"], np.random.default_rng(3)).is_file())
            config[f"{split}_ids"] = str(self.manifests / f"decoder_{split}.json")
            sample = MV_VideoHeadDataset(config, split, seed=0)[0]
            self.assertEqual(sample["render_image"].shape, (2, 3, 32, 32))
            self.assertEqual(sample["ar_features"].shape, (1000, 1024))

    def test_random_group_preserves_all_sequences(self):
        paths = [Path("023") / str(i) for i in range(40)]
        plan = NeRFDatasetAssembler(paths, Path("023/UNION"))
        self.assertEqual(len(paths), 40)
        self.assertEqual(len(plan.src_folders_test), 4)
        self.assertEqual(sorted(plan.src_folders_train + plan.src_folders_test), sorted(paths))


if __name__ == "__main__":
    unittest.main()
