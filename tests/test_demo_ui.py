"""CPU-only tests for the demo's public files and display coordinates."""
import base64
from pathlib import Path
import tempfile
import unittest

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

    def test_refined_label_comes_from_preset_metadata_only(self):
        manifest = self.case / 'demo.json'
        self.assertIn('Precomputed example', app.example_caption(self.case))
        manifest.write_text('{"dental_refinement": "manual_fit"}')
        self.assertIn('Fitted teeth', app.example_caption(self.case))
        self.assertNotIn('demo.json', app.stage(self.case, self.cache))
        for other in ('{}', 'not json', '[]', '{"dental_refinement": "<em>"}'):
            manifest.write_text(other)
            self.assertIn('Precomputed example', app.example_caption(self.case))
        manifest.unlink()
        manifest.symlink_to(self.case / 'portrait.png')
        self.assertIn('Precomputed example', app.example_caption(self.case))
        self.assertNotIn('Fitted teeth', app.example_caption(None))

    def test_generated_status_reports_export_result(self):
        for mode, label in [('auto', 'Teeth refined'), ('skipped', 'Teeth refinement skipped'),
                            ('off', 'Teeth refinement off')]:
            (self.case/'demo.json').write_text('{"dental_refinement":"%s","dental_reason":"<em>"}' % mode)
            caption = app.example_caption(self.case, job='job-42')
            self.assertIn(label, caption)
            self.assertIn('job-42', caption)
            self.assertNotIn('Preset', caption)
            self.assertNotIn('<em>', caption)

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
