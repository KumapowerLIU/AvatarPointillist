"""Exercise portrait selection and staged reuse without a GPU or model weights."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import inference
from scripts import fit_pixel3dmm as pixel


class IdentityTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        stack.callback(os.chdir, Path.cwd())
        os.chdir(root)
        stack.enter_context(patch.object(inference, 'ROOT', root))
        self.fitter = root / 'fit python'
        self.fitter.symlink_to(sys.executable)
        self.external = root / 'pixel3dmm'
        (self.external / 'scripts').mkdir(parents=True)
        (self.external / 'scripts/network_inference.py').touch()
        (self.external / 'configs').mkdir()
        (self.external / 'configs/tracking.yaml').touch()
        stack.enter_context(patch.dict(os.environ, PIXEL3DMM_ROOT=str(self.external),
                                       PIXEL3DMM_PYTHON=str(self.fitter)))
        self.proc = stack.enter_context(patch('inference.subprocess.run', side_effect=self.launch))
        self.decode = stack.enter_context(patch('inference.decode'))
        stack.enter_context(patch('inference.motion_inputs', return_value=32))
        self.out = root / 'run'
        self.ar = self.out / 'ar/ada'
        self.fit = self.out / 'identity/ada'
        self.audit = stack.enter_context(patch('inference.check_ar', return_value=self.ar))

        repo = Path(__file__).resolve().parents[1]
        (root / 'configs').mkdir()
        (root / 'configs/inference_ar.yaml').write_bytes((repo / 'configs/inference_ar.yaml').read_bytes())
        for path in json.loads((repo / 'configs/model_sha256.json').read_text()):
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).touch()
        for name in ('face_indices.npy', 'sampled_points.npy'):
            table = root / 'avatarpointillist/configs/geometry_config' / name
            table.parent.mkdir(parents=True, exist_ok=True)
            table.touch()
        self.image = root / 'source.png'
        Image.new('RGBA', (20, 30), 'red').save(self.image)
        self.shape = root / 'canonical_flame_param.npz'
        np.savez(self.shape, shape=np.ones(300, np.float32))
        self.args = ['--case', 'ada', '--image', str(self.image), '--output', str(self.out)]

    def launch(self, cmd, **kwargs):
        cmd = list(map(str, cmd))
        if '--file_path_test' in cmd:
            manifest = Path(cmd[cmd.index('--file_path_test') + 1])
            source = json.loads(manifest.read_text())['ada']
            self.ar.mkdir(parents=True)
            (self.ar / 'generation.json').write_text(json.dumps(dict(source_paths=source)))
            return
        self.assertEqual(cmd[0], str(self.fitter))
        self.assertEqual(cmd[cmd.index('--pixel3dmm-root') + 1], str(self.external))
        self.assertEqual(cmd[cmd.index('--image') + 1], str(self.image))
        self.assertEqual(cmd[cmd.index('--output') + 1], str(self.fit))
        if '--check' not in cmd:
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                pixel.stage_image(self.image, work)
                (work / 'fit.mp4').write_bytes(b'preview')
                self.fit.parent.mkdir(parents=True, exist_ok=True)
                pixel.export(work, self.fit, np.arange(300, dtype='f'), Path(pixel.FLAME),
                             self.external, {'count': 68})

    def test_default_fits_once_even_with_sibling(self):
        before = self.image.read_bytes(), self.shape.read_bytes()
        inference.main(self.args)
        self.assertEqual(self.proc.call_count, 2)
        self.assertTrue(self.ar.joinpath('generation.json').is_file())
        self.assertEqual(self.audit.call_args.args[2], inference.inputs(self.fit / 'portrait.png', None))
        self.assertEqual(self.decode.call_args.args[0].image, self.fit / 'portrait.png')
        self.assertEqual(before, (self.image.read_bytes(), self.shape.read_bytes()))

    def test_provided_bypasses_fitter(self):
        self.fitter.unlink()
        inference.main(self.args + ['--identity', 'provided'])
        self.assertEqual(self.proc.call_count, 1)
        self.assertEqual(self.audit.call_args.args[2], inference.inputs(self.image, None))
        self.assertEqual(self.decode.call_args.args[0].image, self.image)
        self.assertFalse(self.fit.exists())

    def test_check_does_not_fit_or_generate(self):
        self.shape.unlink()
        inference.main(self.args + ['--check'])
        self.proc.assert_called_once()
        self.assertIn('--check', self.proc.call_args.args[0])
        self.assertFalse(self.out.exists())
        self.decode.assert_not_called()

    def test_failure_does_not_fall_back_to_sibling(self):
        self.proc.side_effect = subprocess.CalledProcessError(1, ['fit'])
        with self.assertRaises(subprocess.CalledProcessError):
            inference.main(self.args)
        self.assertEqual(self.proc.call_count, 1)
        self.assertFalse((self.out / 'inputs/ada.json').exists())
        self.decode.assert_not_called()

    def test_decode_reuses_fit_and_rejects_changed_inputs(self):
        self.shape.unlink()
        inference.main(self.args + ['--stage', 'ar'])
        self.fitter.unlink()
        self.proc.reset_mock()
        args = self.args + ['--stage', 'decode']
        inference.main(args)
        self.assertEqual(self.decode.call_args.args[0].image, self.fit / 'portrait.png')
        original = self.image.read_bytes()
        Image.new('RGBA', (20, 30), 'blue').save(self.image)
        with self.assertRaises(ValueError):
            inference.main(args)
        self.image.write_bytes(original)
        np.savez(self.fit / self.shape.name, shape=np.ones(300, np.float32))
        with self.assertRaises(ValueError):
            inference.main(args)
        self.proc.assert_not_called()
        self.decode.assert_called_once()
