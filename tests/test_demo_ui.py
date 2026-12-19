"""CPU-only tests for the demo's public files and display coordinates."""
import base64
from importlib.util import find_spec
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import app


def ply(fields, row):
    header = ('ply\nformat binary_little_endian 1.0\nelement vertex 1\n' +
              ''.join(f'property float {k}\n' for k in fields.split()) + 'end_header\n')
    return header.encode() + np.asarray(row, dtype='<f4').tobytes()


class DemoUITests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.case = self.root / 'Studio_01'
        self.case.mkdir()
        (self.case / 'portrait.png').write_bytes(b'example')
        self.cache = self.root / '.cache'
        self.cache.mkdir()

    def test_preview_ignores_hidden_folders_and_symlinks(self):
        (self.cache / 'portrait.png').write_bytes(b'private')
        (self.root / 'alias').symlink_to(self.case, target_is_directory=True)
        other = self.root / 'other'
        other.mkdir()
        (other / 'portrait.png').symlink_to(self.case / 'portrait.png')
        self.assertEqual(app.examples_in(self.root), [self.case])
        with self.assertRaises(ValueError):
            app.stage(self.root / 'alias', self.cache)

    def test_captions_do_not_expose_processing_details(self):
        manifest = self.case / 'demo.json'
        preset = app.example_caption(self.case)
        ready = app.example_caption(self.case, job='job-42')
        self.assertIn('Precomputed example', preset)
        self.assertIn('Avatar ready', ready)
        self.assertIn('job-42', ready)
        for mode in ('manual_fit', 'auto', 'skipped', 'off'):
            with self.subTest(mode=mode):
                manifest.write_text('{"dental_refinement":"%s","dental_reason":"<em>"}' % mode)
                self.assertEqual(app.example_caption(self.case), preset)
                self.assertEqual(app.example_caption(self.case, job='job-42'), ready)
        self.assertNotIn('demo.json', app.stage(self.case, self.cache))

    def test_caption_escapes_case_and_job_names(self):
        self.assertIn('&lt;sample&gt;', app.example_caption(self.root/'<sample>'))
        self.assertIn('&lt;job&gt;', app.example_caption(self.case, job='<job>'))
        self.assertIn('Ready to generate', app.example_caption(None))

    @unittest.skipUnless(find_spec('gradio'), 'requires the optional Gradio environment')
    def test_generation_takes_only_portrait_and_mask(self):
        options = SimpleNamespace(preview_only=False, examples=self.root/'empty', fast=True,
                                  frames=0, output_root=self.root/'jobs')
        with patch.dict(os.environ, GRADIO_ANALYTICS_ENABLED='False'), \
                patch.object(app, 'can_generate', return_value=True):
            web = app.build_app(options, self.cache)
        endpoint = web.get_api_info()['named_endpoints']['/generate']
        self.assertEqual([p['parameter_name'] for p in endpoint['parameters']], ['image', 'mask'])
        self.assertNotIn('checkbox', [c['type'] for c in web.config['components']])
        generate = next(f.fn for f in web.fns.values() if f.api_name == 'generate')
        media = {key: self.case/key for key in app.DOWNLOADS}
        media['point_cloud.ply'].write_bytes(ply('x y z', [1, 2, 3]))
        with patch('demo.run_demo', autospec=True) as run, patch.object(app, 'stage', return_value=media):
            results = generate(self.case/'portrait.png', None)
        self.assertNotIn('refine_teeth', run.call_args.kwargs)
        self.assertTrue(run.call_args.kwargs['fast'])
        downloads = results[-len(app.DOWNLOADS):]
        self.assertEqual([d['value'] for d in downloads], list(media.values()))
        self.assertTrue(all(d['interactive'] for d in downloads))

    def test_only_copy_named_finished_outputs(self):
        log = self.case / 'job.log'
        log.write_bytes(b'private')
        (self.case / 'avatar.zip').symlink_to(log)
        (self.case / 'preview.png').touch()
        first = app.stage(self.case, self.cache)['portrait.png']
        second = app.stage(self.case, self.cache)['portrait.png']
        self.assertNotEqual(first.parent, second.parent)
        self.assertEqual(list(first.parent.iterdir()), [first])
        self.assertEqual(first.read_bytes(), b'example')
        self.assertTrue(first.is_relative_to(self.cache))

    def test_cloud_is_little_endian_xyz(self):
        source = self.case / 'point_cloud.ply'
        content = ply('x y z', [1, 2, 3])
        source.write_bytes(content)
        self.assertEqual(base64.b64decode(app.cloud(source)), content[-12:])
        source.write_bytes(content[:-1])
        self.assertEqual(app.cloud(source), '')
        self.assertEqual(app.cloud(None), '')

    def test_viewer_copy_preserves_original_download(self):
        fields = 'x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'
        content = ply(fields, [1, 2, 3, 0, 0, 0, .1, .3, .6, .9, 0, 0, 0, 1, 0, 0, 0])
        name = 'gaussian_avatar.ply'
        (self.case / name).write_bytes(content)
        files = app.stage(self.case, self.cache)
        self.assertEqual((self.case / name).read_bytes(), content)
        self.assertEqual(files[name].read_bytes(), content)
        display = np.frombuffer(files['viewer.ply'].read_bytes()[-68:], dtype='<f4')
        np.testing.assert_allclose(display[:3], [4.4, -2.01 * 4.4, -3.04 * 4.4])
        np.testing.assert_allclose(display[6:10], [.1, .3, .6, .9])
        np.testing.assert_allclose(display[10:13], np.log(4.4))
        np.testing.assert_allclose(display[13:], [0, 1, 0, 0])


if __name__ == '__main__':
    unittest.main()
