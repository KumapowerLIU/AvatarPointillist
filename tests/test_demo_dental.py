"""Regression checks for the automatic render-only dental fit."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.dental import fit_gaussians
from scripts.demo_export import _export_geometry


def teeth_scene():
    x = np.linspace(-24, 24, 15, dtype=np.float32)
    rim = np.column_stack((x, x * 0 - 46, 46 - (x / 6)**2))
    xyz = np.tile([0., -.046, .045], (20, 1)).astype(np.float32)
    xyz[:, 0] = np.linspace(-.008, .008, 20)
    xyz[-1, 1] = .04  # A bright splat far above the mouth
    upper = np.arange(20) < 10
    lower = ~upper
    attrs = dict(xyz=xyz, offset=np.zeros_like(xyz), scaling=np.full_like(xyz, .0004),
                 opacity=np.full((20, 1), .6, np.float32), shs=np.full((20, 1, 3), .66, np.float32),
                 rotation=np.tile(np.array([1., 0., 0., 0.], np.float32), (20, 1)))
    attrs['shs'][0] = .18  # Dark mouth interior on the same triangle
    return attrs, upper, lower, rim


class DentalTests(unittest.TestCase):
    def test_fit_is_deterministic_and_preserves_original(self):
        src, upper, lower, rim = teeth_scene()
        backup = {k: v.copy() for k, v in src.items()}
        fitted, top, report = fit_gaussians(src, upper, lower, rim)
        repeat, _, _ = fit_gaussians(src, upper, lower, rim)
        self.assertEqual(report['dental_refinement'], 'auto')
        n = len(src['xyz'])
        self.assertGreater(top, 0)
        self.assertGreater(report['gaussians'], n + top)
        for key, value in fitted.items():
            np.testing.assert_array_equal(src[key], backup[key])
            np.testing.assert_array_equal(value, repeat[key])
            self.assertEqual(len(value), report['gaussians'])
            self.assertTrue(np.isfinite(value).all())
        np.testing.assert_array_equal(fitted['xyz'][:n], src['xyz'])
        np.testing.assert_array_equal(fitted['offset'][n:], 0.)
        np.testing.assert_array_equal(fitted['opacity'][[0, n-1]], src['opacity'][[0, n-1]])
        self.assertLess(fitted['opacity'][3, 0], .05)
        self.assertGreater(fitted['xyz'][n:n+top, 1].mean(), fitted['xyz'][n+top:, 1].mean())

    def test_uncertain_fit_keeps_raw_gaussians(self):
        gs, upper, lower, rim = teeth_scene()
        for mask, edge in ((upper & False, rim), (upper, rim[:10]), (upper, rim * 100)):
            out, count, report = fit_gaussians(gs, mask, lower, edge)
            self.assertIs(out, gs)
            self.assertEqual(count, 0)
            self.assertEqual(report['dental_refinement'], 'skipped')
            self.assertTrue(report['dental_reason'])

    def test_only_gaussian_ply_grows(self):
        gs, upper, lower, rim = teeth_scene()
        out, _, meta = fit_gaussians(gs, upper, lower, rim)
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            _export_geometry(dest, gs['xyz'], gs, out)
            for name, count in [('point_cloud', 20), ('gaussian_avatar', meta['gaussians'])]:
                header = (dest / (name + '.ply')).read_bytes().split(b'end_header')[0]
                self.assertIn(f'element vertex {count}\n'.encode(), header)
            out['xyz'][0] += .01
            with self.assertRaisesRegex(ValueError, 'original Gaussian centers'):
                _export_geometry(dest, gs['xyz'], gs, out)


if __name__ == '__main__':
    unittest.main()
