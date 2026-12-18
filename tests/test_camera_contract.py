"""CPU tests for the actual camera and motion-loading methods, without CUDA extensions.

Run: python -m unittest discover -s tests -p 'test_camera*.py' -v
"""
import ast
from collections import defaultdict
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Optional
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'avatarpointillist/gstransformer'
spec = importlib.util.spec_from_file_location('camera_contract', PACKAGE / 'utils/camera_contract.py')
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)


def extracted(path, names, namespace):
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


CAMERA = extracted(PACKAGE / 'models/rendering/gs_renderer.py',
    {'Camera', 'getProjectionMatrix', 'intrinsic_to_fov'},
    dict(torch=torch, np=np, math=math, fix_enabled=contract.fix_enabled,
         pinhole_projection=contract.pinhole_projection))
DATA = extracted(PACKAGE / 'utils/data_prepare.py',
    {'center_crop_according_to_mask', 'load_cam_pose', 'prepare_motion_seqs'},
    dict(torch=torch, np=np, math=math, os=os, json=json, Image=Image, cv2=cv2,
         Optional=Optional, defaultdict=defaultdict, tqdm=lambda values, **kw: values,
         fix_enabled=contract.fix_enabled, checked_hw=contract.checked_hw,
         resolve_render_hw=contract.resolve_render_hw,
         inclusive_crop_bounds=contract.inclusive_crop_bounds,
         fit_image_to_canvas=contract.fit_image_to_canvas))


class CameraContractTests(unittest.TestCase):
    def test_real_camera_projects_with_full_k(self):
        k = torch.eye(4)
        k[0, 0], k[1, 1], k[0, 2], k[1, 2] = 2049.1802, 2049.1929, 274.8362, 401.1301
        c2w = torch.eye(4)
        c2w[:3, 3] = torch.tensor([.2, -.3, .4])
        camera_points = torch.tensor([[0., 0., 1., 1.], [.08, -.12, 2., 1.], [-.1, .03, .8, 1.]])
        world = camera_points @ c2w.T
        with patch.dict(os.environ, {'AP_CAMERA_FIX': '1'}):
            camera = CAMERA['Camera'].from_c2w(c2w, k, 802, 550)
        clip = world @ camera.full_proj_transform
        ndc = clip[:, :2] / clip[:, 3:4]
        pixels = ((ndc + 1) * torch.tensor([550, 802]) - 1) / 2
        expected = camera_points[:, :2] / camera_points[:, 2:3] * k.diag()[:2] + k[:2, 2]
        torch.testing.assert_close(pixels, expected, atol=1e-4, rtol=1e-6)

    def test_legacy_projection_is_unchanged(self):
        k = torch.eye(4)
        k[0, 0], k[1, 1], k[0, 2], k[1, 2] = 2049.18, 2049.19, 274.836, 401.130
        with patch.dict(os.environ, {'AP_CAMERA_FIX': '0'}):
            self.assertEqual(contract.resolve_render_hw(k, (802, 550)), (802, 549))
            camera = CAMERA['Camera'].from_c2w(torch.eye(4), k, 802, 549)
        expected = CAMERA['getProjectionMatrix'](.01, 100., camera.FoVx, camera.FoVy).T
        self.assertTrue(torch.equal(camera.projection_matrix, expected))

    def test_explicit_dimensions_do_not_come_from_principal_point(self):
        k = np.eye(4); k[0, 2], k[1, 2] = 17.3, 21.2
        with patch.dict(os.environ, {'AP_CAMERA_FIX': '1'}):
            self.assertEqual(contract.resolve_render_hw(k, (802, 550)), (802, 550))
            with self.assertRaises(ValueError):
                contract.resolve_render_hw(k)
            with self.assertRaises(ValueError):
                contract.resolve_render_hw(k, (802, 550.5))

    def test_crop_keeps_inclusive_edges_even_and_odd(self):
        for size in (5, 8, 802):
            mask = np.ones((size, size), np.float32)
            image = np.zeros((size, size, 3))
            with patch.dict(os.environ, {'AP_CROP_FIX': '1'}):
                crop, cropped_mask, x0, y0 = DATA['center_crop_according_to_mask'](image, mask, 1., [1., 1.])
            self.assertEqual((x0, y0), (0, 0))
            self.assertEqual(crop.shape[:2], mask.shape)
            self.assertEqual(cropped_mask.sum(), mask.sum())

    def test_076_crop_regression_and_legacy(self):
        # The observed 076 foreground ends at inclusive y=733 after square padding.
        mask = np.zeros((802, 802), np.float32)
        mask[110:734, 126:676] = 1
        image = np.zeros((802, 802, 3))
        with patch.dict(os.environ, {'AP_CROP_FIX': '0'}):
            crop, old, x0, y0 = DATA['center_crop_according_to_mask'](image, mask, 1., [1., 1.])
            self.assertEqual((crop.shape[:2], x0, y0), ((664, 664), 69, 69))
            self.assertLess(old.sum(), mask.sum())
        with patch.dict(os.environ, {'AP_CROP_FIX': '1'}):
            crop, new, x0, y0 = DATA['center_crop_according_to_mask'](image, mask, 1., [1., 1.])
            self.assertEqual((crop.shape[:2], x0, y0), ((666, 666), 68, 68))
            self.assertEqual(new.sum(), mask.sum())

    def test_reference_letterbox_preserves_square(self):
        image = np.zeros((518, 518, 3), np.uint8)
        fitted = contract.fit_image_to_canvas(image, 802, 550,
            lambda img, size: cv2.resize(img, size, interpolation=cv2.INTER_AREA))
        self.assertEqual(fitted.shape, (802, 550, 3))
        ys, xs = np.where((fitted == 0).all(-1))
        self.assertEqual((ys.min(), ys.max(), xs.min(), xs.max()), (126, 675, 0, 549))

    def test_display_toggle_keeps_camera_and_explicit_size(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            Image.fromarray(np.full((802, 550, 3), 100, np.uint8)).save(folder / 'rgb.png')
            Image.fromarray(np.full((802, 550), 255, np.uint8)).save(folder / 'mask.png')
            frame = dict(h=802, w=550, fl_x=2049.18, fl_y=2049.19,
                         cx=274.836, cy=401.130, transform_matrix=np.eye(4).tolist(),
                         file_path='rgb.png', fg_mask_path='mask.png', flame_param_path='pose.npz')
            (folder / 'transforms.json').write_text(json.dumps({'frames': [frame, frame]}))
            DATA['load_flame_params'] = lambda *args: {'expr': torch.zeros(100)}
            # If the fixed display branch calls camera-changing preprocess, fail.
            DATA['preprocess_image'] = lambda *args, **kw: self.fail('Display changed geometry')
            kwargs = dict(motion_seqs_dir=str(folder) + '/', image_folder=None, save_root=str(folder),
                fps=30, bg_color=1., aspect_standard=1., enlarge_ratio=[1., 1.],
                render_image_res=512, need_mask=True, shape_param=torch.zeros(300))
            for camera_fix in ('0', '1'):
                with patch.dict(os.environ, {'AP_CAMERA_FIX': camera_fix, 'AP_DISPLAY_FIX': '1'}):
                    hidden = DATA['prepare_motion_seqs'](**kwargs, vis_rgb=False)
                    shown = DATA['prepare_motion_seqs'](**kwargs, vis_rgb=True)
                self.assertTrue(torch.equal(hidden['render_c2ws'], shown['render_c2ws']))
                self.assertTrue(torch.equal(hidden['render_intrs'], shown['render_intrs']))
                self.assertEqual(shown['render_hw'], (802, 550) if camera_fix == '1' else None)
                self.assertEqual(tuple(shown['vis_ori_rgbs'].shape), (2, 802, 550 if camera_fix == '1' else 549, 3))


if __name__ == '__main__':
    unittest.main()
