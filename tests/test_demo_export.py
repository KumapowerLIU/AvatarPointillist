"""CPU-only checks for Gaussian export, camera motion and fresh-run isolation."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image

from scripts import demo_export as demo


def scene():
    points = np.array([[.01, .03, -.02], [0., -.02, .04]], np.float32)
    offset = np.array([[.001, .002, .003], [.02, 0., -.01]], np.float32)
    return points, dict(
        xyz=points + offset, offset=offset,
        opacity=np.array([[.75], [.995]], np.float32),
        scaling=np.array([[.01, .003, .005], [.004, .01, .005]], np.float32),
        rotation=np.array([[1., 0., 0., 0.], [.5, -.5, .5, .5]], np.float32),
        shs=np.array([[[.1, .2, .3]], [[.91, .7, .5]]], np.float32))


def read_ply(path):
    header, buf = path.read_bytes().split(b'end_header\n')
    lines = header.decode().splitlines()
    columns = [line.split()[-1] for line in lines[3:]]
    if lines[:2] != ['ply', 'format binary_little_endian 1.0']:
        raise ValueError('Wrong PLY format')
    return columns, np.frombuffer(buf, dtype='<f4').reshape(int(lines[2].split()[-1]), len(columns))


class DemoExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / 'exports'
        self.dest.mkdir()

    def test_ply_order_and_inverse_activations(self):
        points, gs = scene()
        demo._export_geometry(self.dest, points, gs)
        names, xyz = read_ply(self.dest / 'point_cloud.ply')
        self.assertEqual(names, ['x', 'y', 'z'])
        np.testing.assert_array_equal(xyz, points)
        names, values = read_ply(self.dest / 'gaussian_avatar.ply')
        self.assertEqual(names, 'x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 '
                                'rot_0 rot_1 rot_2 rot_3'.split())
        np.testing.assert_array_equal(values[:, :3], gs['xyz'])
        np.testing.assert_array_equal(values[:, 3:6], np.zeros_like(points))
        np.testing.assert_allclose(values[:, 6:9] * 0.28209479177387814 + .5, gs['shs'][:, 0], atol=1e-7)
        np.testing.assert_allclose(1. / (1. + np.exp(-values[:, 9:10])), gs['opacity'], atol=1e-7)
        np.testing.assert_allclose(np.exp(values[:, 10:13]), gs['scaling'], rtol=1e-6)
        np.testing.assert_array_equal(values[:, 13:], gs['rotation'])

    def test_finite_logits_for_saturated_opacity(self):
        points, gs = scene()
        gs['opacity'][:, 0] = [0., 1.]
        demo._export_geometry(self.dest, points, gs)
        _, values = read_ply(self.dest / 'gaussian_avatar.ply')
        self.assertTrue(np.isfinite(values).all())
        np.testing.assert_allclose(1. / (1. + np.exp(-values[:, 9:10])), gs['opacity'], atol=1e-7)

    def test_invalid_attributes_and_stale_alignment_fail_before_writing(self):
        for key, bad in [('rotation', 0.), ('opacity', 2.), ('scaling', 0.), ('shs', np.nan),
                         ('offset', .9), ('xyz', np.inf)]:
            points, gs = scene()
            gs[key].fill(bad)
            with self.subTest(key=key), self.assertRaises(ValueError):
                demo._export_geometry(self.dest, points, gs)
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_camera_moves_but_aims_at_one_point(self):
        for phase, yaw in [(0, 0), (.25, 60), (.5, 0), (.75, -60), (1, 0)]:
            c, k = demo._orbit_camera(phase)
            r = c[:3, :3]
            np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-6)
            self.assertAlmostEqual(float(np.linalg.det(r)), 1., places=6)
            np.testing.assert_allclose(c[:3, 3] + 1.17 * c[:3, 2], [0., -.01, -.04], atol=1e-6)
            self.assertAlmostEqual(float(np.rad2deg(np.arctan2(-r[0, 2], -r[2, 2]))), yaw, places=4)
            self.assertEqual((k[0, 2], k[1, 2]), (319.5, 319.5))

    def test_orbit_reprojects_gaussians_and_decodes(self):
        _, gs = scene()
        demo._orbit(self.dest, gs, lambda *_: None, length=4)
        reader = ff.read_frames(str(self.dest / 'rotation.mp4'))
        metadata = next(reader)
        frames = list(reader)
        self.assertEqual(tuple(metadata['size']), (640, 640))
        self.assertEqual(metadata['fps'], 30)
        self.assertEqual(len(frames), 4)
        self.assertNotEqual(frames[1], frames[3])
        with Image.open(self.dest / 'preview.png') as image:
            self.assertLess(np.asarray(image).min(), 200)

    def test_failed_motion_keeps_staging_clean_and_existing_exports_are_protected(self):
        ar, folder = self.root / 'ar/one', self.root / 'decoder/one'
        ar.mkdir(parents=True)
        (folder / 'diagnostics').mkdir(parents=True)
        _, gs = scene()
        gs['xyz'] = gs['offset'].copy()
        canonical = folder / 'diagnostics/canonical_gaussian_000.npz'
        np.savez(canonical, **gs)
        (folder / 'decoder-complete.json').write_text(json.dumps(dict(
            case='one', canonical_sha256=demo.sha(canonical))))
        (ar / 'generation.json').write_text(json.dumps(dict(
            sample_id='one', status='complete', num_points=2,
            parameters=dict(n_discrete_size=1024, global_min=[0]*3, global_max=[1]*3))))
        tokens = ar / (demo.STEM + '.npy')
        np.save(tokens, np.array([[11168]*4 + [0, 0, 0, 1024]*2]))
        (self.root / 'one-ar.json').write_text(json.dumps(dict(
            source=str(ar.resolve()), sha256={tokens.name: demo.sha(tokens)}, contract=dict(num_points=2))))
        with patch.object(demo, '_orbit'), patch.object(subprocess, 'run',
                side_effect=subprocess.CalledProcessError(1, 'driver')) as worker:
            with self.assertRaises(subprocess.CalledProcessError):
                demo.export_demo(self.root, 'one', self.dest, frames=4)
            self.assertEqual(worker.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
            self.assertEqual(list(self.dest.iterdir()), [])
            path = self.dest / 'animation.mp4'
            path.write_bytes(b'previous animation')
            with self.assertRaises(FileExistsError):
                demo.export_demo(self.root, 'one', self.dest)
            self.assertEqual(path.read_bytes(), b'previous animation')
            worker.assert_called_once()


if __name__ == '__main__':
    unittest.main()
