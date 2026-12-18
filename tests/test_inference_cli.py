"""Preflight and failure isolation require no GPU or model weights."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from inference import inputs, motion_inputs, main, FLAGS
from scripts.inference_support import sha
from check_ar_prefix import MEAN_FLOOR_SHA256


class InferenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = self.root / 'face.png'
        self.mask = self.root / 'fg.png'
        self.shape = self.root / 'canonical_flame_param.npz'
        np.savez(self.shape, shape=np.zeros(300, np.float32))
        Image.new('RGB', (20, 30), 'blue').save(self.image)
        Image.new('L', (20, 30), 255).save(self.mask)

    def test_inputs_explicit_mask_or_alpha(self):
        self.assertEqual(inputs(self.image, self.mask)['flame_path'], str(self.shape))
        with self.assertRaises(ValueError):
            inputs(self.image, None)
        Image.new('L', (20, 30), 0).save(self.mask)
        with self.assertRaises(ValueError):
            inputs(self.image, self.mask)
        Image.new('RGBA', (20, 30), 'red').save(self.image)
        with self.assertRaises(ValueError):
            inputs(self.image, self.mask)
        inputs(self.image, None)

    def test_invalid_shape(self):
        for bad in (np.zeros(3), np.arange(300), np.full(300, np.nan)):
            np.savez(self.shape, shape=bad)
            with self.assertRaises(ValueError):
                inputs(self.image, self.mask)

    def test_reject_partial_camera_sets_and_bad_order(self):
        np.savez(self.root/'time.npz', **{k: np.zeros((1, n), np.float32) for k, n in
                 dict(expr=100, rotation=3, neck_pose=3, jaw_pose=3, eyes_pose=6, translation=3).items()})
        frames = [dict(camera_index=i, flame_param_path='time.npz', h=802, w=550, fl_x=500,
                       fl_y=500, cx=275, cy=401, transform_matrix=np.eye(4).tolist()) for i in range(16)]
        path = self.root / 'transforms.json'
        path.write_text(json.dumps(dict(frames=frames)))
        self.assertEqual(motion_inputs(self.root), 16)
        for bad in ([], frames[:-1], frames*2, frames[:-1]+frames[:1]):
            path.write_text(json.dumps(dict(frames=bad)))
            with self.assertRaises(ValueError):
                motion_inputs(self.root)

    def test_preflight_aborts_before_launch(self):
        with patch('inference.subprocess.run') as proc, self.assertRaises(ValueError):
            main(['--image', str(self.image), '--output', str(self.root/'run')])
        proc.assert_not_called()
        self.assertFalse((self.root/'run').exists())

    def test_reference_contract(self):
        from omegaconf import OmegaConf
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(sha(root/'sequence_mean_floor.npy'), MEAN_FLOOR_SHA256)
        train = OmegaConf.load(root/'configs/train_ar.yaml')
        inference = OmegaConf.load(root/'configs/inference_ar.yaml')
        for field in inference:
            self.assertEqual(train[field], inference[field])
        for mode in ('train', 'inference'):
            cfg = OmegaConf.load(root/f'configs/{mode}_decoder.yaml')
            self.assertTrue(cfg.model.use_ar_embedding_as_condition and cfg.model.use_binding_as_condion)
            self.assertEqual(cfg.model.gs_xyz_offset_max_step, .2)
        self.assertEqual(FLAGS['AP_ROTATE_GS'], '1')
        self.assertEqual(FLAGS['AP_STABLE_INTERP'], '1')
        self.assertEqual(FLAGS['AP_CLEAN_SHOULDERS'], '0')
