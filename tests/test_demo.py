"""Exercise demo routing, local matting and the public archive without a GPU."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import zipfile

import numpy as np
from PIL import Image

import demo
from scripts import portrait_matte as matte


class DemoTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = self.root/'image.png'
        self.output = self.root/'out'
        self.output.mkdir()
        Image.new('RGB', (6, 4), 'red').save(self.image)
        self.mask = self.root/'mask.png'
        self.alpha = Image.new('L', (6, 4), 0)
        self.alpha.paste(255, (2, 0, 4, 4))
        self.alpha.putpixel((1, 1), 48)
        self.alpha.save(self.mask)

    def test_grayscale_mask_feeds_all_three_stages(self):
        with patch.object(matte, 'modnet', side_effect=AssertionError):
            image, mode = matte.prepare_portrait(self.image, self.output, self.mask)
        self.assertEqual(mode, 'provided')
        with Image.open(image) as photo, Image.open(self.output/'mask.png') as fg:
            self.assertEqual(photo.mode, 'RGBA')
            self.assertEqual(photo.getchannel('A').tobytes(), self.alpha.tobytes())
            self.assertEqual(fg.tobytes(), self.alpha.tobytes())

    def test_existing_alpha_is_kept_exactly_and_not_matted_twice(self):
        photo = Image.new('RGBA', (6, 4), 'blue')
        photo.putalpha(self.alpha)
        photo.save(self.image)
        with patch.object(matte, 'modnet', side_effect=AssertionError):
            image, mode = matte.prepare_portrait(self.image, self.output)
        self.assertEqual(mode, 'alpha')
        with Image.open(image) as cutout:
            self.assertEqual(cutout.tobytes(), photo.tobytes())
        with Image.open(self.output/'portrait.png') as exported:
            self.assertEqual(exported.getpixel((0, 0)), (255, 255, 255))
        with self.assertRaisesRegex(ValueError, 'either'):
            matte.prepare_portrait(self.image, self.output, self.mask)

    def test_opaque_rgba_and_rgb_use_soft_matte(self):
        for mode in ('RGB', 'RGBA'):
            Image.new(mode, (6, 4), 'blue').save(self.image)
            with patch.object(matte, 'modnet', return_value=self.alpha) as run:
                path, source = matte.prepare_portrait(self.image, self.output)
            self.assertEqual(source, 'modnet')
            self.assertEqual(run.call_args.args[0].mode, 'RGB')
            with Image.open(path) as cutout:
                self.assertEqual(cutout.getchannel('A').tobytes(), self.alpha.tobytes())

    def test_jpeg_orientation_applied_and_metadata_stripped(self):
        path = self.root/'photo.jpg'
        exif = Image.Exif()
        exif[274], exif[270] = 6, 'private'
        Image.new('RGB', (4, 6)).save(path, exif=exif)
        photo, _ = matte.prepare_portrait(path, self.output, self.mask)
        with Image.open(photo) as img:
            self.assertEqual(img.size, (6, 4))
            self.assertFalse(img.getexif())

    def test_reject_empty_or_unsupported_inputs(self):
        Image.new('L', (8200, 2)).save(self.mask)
        with self.assertRaisesRegex(ValueError, '8192'):
            matte.read_photo(self.mask)
        for mode, size in [('L', (2, 2)), ('RGB', (6, 4)), ('L', (6, 4))]:
            Image.new(mode, size, 0).save(self.mask)
            with self.assertRaises(ValueError):
                matte.prepare_portrait(self.image, self.output, self.mask)
        for opacity in [0, 255]:
            with patch.object(matte, 'modnet', return_value=Image.new('L', (6, 4), opacity)):
                with self.assertRaises(ValueError):
                    matte.prepare_portrait(self.image, self.output)
        self.alpha.save(self.image, format='GIF')
        with self.assertRaises(ValueError):
            matte.read_photo(self.image)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_offline_mode_no_network_or_unverified_weights(self):
        with patch.dict(os.environ, {'HF_HUB_OFFLINE': '1', 'AP_MODNET_PATH': str(self.root/'net')}), \
                patch('urllib.request.urlopen', side_effect=AssertionError):
            with self.assertRaises(FileNotFoundError):
                matte.weights()
            (self.root/'net').write_bytes(b'invalid')
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                matte.weights()

    def test_download_is_atomic_and_digest_checked_on_reuse(self):
        blob = b'model'
        with patch.dict(os.environ, {'HF_HUB_OFFLINE': '0', 'AP_MODNET_PATH': ''}), \
                patch.object(Path, 'home', return_value=self.root), \
                patch.object(matte, 'DIGEST', hashlib.sha256(blob).hexdigest()), \
                patch('urllib.request.urlopen', side_effect=[io.BytesIO(b'partial'), io.BytesIO(blob)]) as get:
            with self.assertRaises(ValueError):
                matte.weights()
            self.assertFalse(list((self.root/'.cache/avatarpointillist').iterdir()))
            self.assertEqual(matte.weights().read_bytes(), blob)
            self.assertEqual(matte.weights().read_bytes(), blob)
            self.assertEqual(get.call_count, 2)

    def test_preserve_existing_destination_and_invalid_case(self):
        with patch.object(demo, 'generate', side_effect=AssertionError):
            with self.assertRaises(FileExistsError):
                demo.run_demo(self.image, self.output)
            with self.assertRaises(ValueError):
                demo.run_demo(self.image, self.root/'fresh', case='../bad')

    def test_bad_controls_detected_before_inference(self):
        controls = self.root/'controls.npz'
        arrays = dict(expr=100, jaw_pose=3, eyes_pose=6, neck_pose=3, rotation=3, translation=3)
        values = {k: np.zeros((2, size)) for k, size in arrays.items()}
        np.savez(controls, **values)
        with patch('scripts.cpu_raster._backend'), patch.object(matte, 'modnet', return_value=self.alpha), \
                patch.object(demo, 'generate', side_effect=AssertionError):
            self.assertEqual(demo.check_replay(0, controls), 2)
            self.assertEqual(demo.check_replay(1, controls), 1)
            with self.assertRaises(ValueError):
                demo.run_demo(self.image, self.root/'fresh', frames=3, controls=controls)
            values['expr'][1, 1] = np.nan
            np.savez(controls, **values)
            with self.assertRaises(ValueError):
                demo.run_demo(self.image, self.root/'fresh', controls=controls)
            self.assertFalse((self.root/'fresh').exists())

    def test_command_progress_and_failure_details(self):
        progress = MagicMock()
        # Gradio progress objects can be falsey until iteration starts.
        progress.__bool__.return_value = False
        with patch('subprocess.Popen') as proc:
            child = proc.return_value.__enter__.return_value
            child.stdout = iter(['Loss 200: 400/800', '[AR] tokens=30000/120000',
                                 'Test completed!', 'ValueError: Invalid checkpoint'])
            child.wait.return_value = 1
            with self.assertRaisesRegex(RuntimeError, 'Invalid checkpoint'):
                demo.generate(self.image, self.output/'run', 'photo', True, progress)
            args = proc.call_args.args[0]
            self.assertIn('--fast', args)
            self.assertNotIn('--mask', args)
            self.assertNotIn('--no-height-rollback', args)
            self.assertNotIn('--identity', args)
            self.assertNotIn('--no-teeth', args)
            steps = [c.args[0] for c in progress.call_args_list]
            self.assertEqual(steps, sorted(steps))
            self.assertIn(.75, steps)
            self.assertTrue(any('Generating geometry' in c.args[1] for c in progress.call_args_list))

    def test_generation_progress_ends_with_a_neutral_message(self):
        run = self.output / 'run'
        ar = run / 'ar' / 'portrait'
        ar.mkdir(parents=True)
        (ar / 'generation.json').write_text('{"num_points": 42, "prompt_tokens": 1000}')
        for name in demo.FILES[:2]:
            (self.output / name).write_bytes(self.image.read_bytes())

        def export(run, case, stage, **kwargs):
            for name in demo.FILES[2:]:
                (stage / name).write_bytes(name.encode())
            return metadata

        for mode in ('auto', 'skipped'):
            metadata = {'dental_refinement': mode}
            if mode == 'skipped':
                metadata['dental_reason'] = 'Uncertain mouth fit'
            progress = MagicMock()
            with self.subTest(mode=mode), patch('scripts.demo_export.export_demo', side_effect=export) as render:
                demo.finish(run, 'portrait', self.output, 0, None, progress, {})
                self.assertTrue(render.call_args.kwargs['refine_teeth'])
                self.assertEqual(progress.call_args.args, (1., 'Avatar ready'))
                for call in progress.call_args_list:
                    self.assertNotRegex(call.args[1].lower(), 'dental|teeth|rollback|mouth fit')
                self.assertEqual(json.loads((self.output/'demo.json').read_text())['dental_refinement'], mode)

    def test_no_teeth_forwarded_to_inference(self):
        with patch('subprocess.Popen') as proc:
            child = proc.return_value.__enter__.return_value
            child.stdout = iter([])
            child.wait.return_value = 0
            demo.generate(self.image, self.output/'run', 'photo', False, None, refine_teeth=False)
            self.assertIn('--no-teeth', proc.call_args.args[0])

    def test_teeth_default_opt_out_and_actual_export_receipt(self):
        def generate(image, run, case, fast, progress, *, refine_teeth):
            ar = run/'ar'/case
            ar.mkdir(parents=True)
            (ar/'generation.json').write_text(json.dumps(dict(
                num_points=42, prompt_tokens=1000, source_paths={'img_path': str(image)})))
            (run/(case+'-ar.json')).write_text('{}')
            diag = run/'decoder'/case/'diagnostics'
            diag.mkdir(parents=True)
            (diag/'source_original.png').write_bytes(image.read_bytes())

        def export(run, case, stage, **options):
            for name in demo.FILES[2:]:
                (stage/name).write_bytes(name.encode())
            return metadata

        image = ['--image', str(self.image), '--mask', str(self.mask)]
        reuse = ['--from-run', str(self.root/'new'/'run'), '--case', 'portrait']
        for folder, args, mode in [
                ('new', image, 'auto'), ('raw', image + ['--no-teeth'], 'off'),
                ('copy', reuse, 'skipped'), ('raw-copy', reuse + ['--no-teeth'], 'off')]:
            metadata = dict(gaussians=76 if mode == 'auto' else 42, dental_refinement=mode)
            if mode == 'skipped':
                metadata['dental_reason'] = 'Uncertain mouth fit'
            output = self.root/folder
            with self.subTest(folder=folder), patch('sys.argv', ['demo.py', *args, '--output', str(output)]), \
                    patch.object(demo, 'generate', side_effect=generate) as inference, \
                    patch.object(demo, 'check_replay', return_value=5), patch('inference.check_ar'), \
                    patch('scripts.demo_export.export_demo', side_effect=export) as render, \
                    patch('sys.stdout', new_callable=io.StringIO) as stdout:
                demo.main()
                self.assertEqual(inference.call_count, int('--image' in args))
                if '--image' in args:
                    self.assertIs(inference.call_args.kwargs['refine_teeth'], mode != 'off')
                self.assertIs(render.call_args.kwargs['refine_teeth'], mode != 'off')
                receipt = json.loads((output/'demo.json').read_text())
                self.assertEqual(receipt['points'], 42)
                self.assertEqual(receipt['motion_frames'], 5)
                self.assertEqual({k: receipt[k] for k in metadata}, metadata)
                with zipfile.ZipFile(output/'avatar.zip') as bundle:
                    self.assertEqual(json.loads(bundle.read('demo.json')), receipt)
                if mode == 'skipped':
                    self.assertIn(metadata['dental_reason'], stdout.getvalue())
                    self.assertNotIn('Teeth refined', stdout.getvalue())

    def test_zip_only_contains_public_assets_and_verified_hashes(self):
        for name in (*demo.FILES, 'inference.log', 'private.npy'):
            (self.output/name).write_bytes(name.encode())
        demo.package(self.output, {'case': 'photo'})
        with zipfile.ZipFile(self.output/'avatar.zip') as bundle:
            self.assertIsNone(bundle.testzip())
            self.assertEqual(set(bundle.namelist()), {*demo.FILES, 'demo.json'})
            receipt = json.loads(bundle.read('demo.json'))
            for name in demo.FILES:
                self.assertEqual(receipt['sha256'][name], hashlib.sha256(bundle.read(name)).hexdigest())


if __name__ == '__main__':
    unittest.main()
