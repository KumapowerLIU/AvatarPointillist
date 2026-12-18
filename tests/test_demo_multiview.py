"""Check render-only refinement routing without model weights or CUDA extensions."""
import ast
from collections import defaultdict
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import inference


def single_view_method():
    # As in test_camera_contract, load the real method without the CUDA imports.
    path = Path(__file__).resolve().parents[1] / 'avatarpointillist/gstransformer/models/modeling_lam.py'
    method = next(n for n in ast.walk(ast.parse(path.read_text()))
                  if isinstance(n, ast.FunctionDef) and n.name == 'infer_single_view')
    method.decorator_list = []
    scope = dict(defaultdict=defaultdict, math=math, torch=SimpleNamespace(float32=np.float32),
                 rearrange=Mock(), resolve_render_hw=lambda intr, hw: hw)
    exec(compile(ast.Module([method], []), str(path), 'exec'), scope)
    return scope['infer_single_view']


class MultiviewTests(unittest.TestCase):
    def test_cli_default_and_opt_out(self):
        self.addCleanup(os.chdir, os.getcwd())
        for switches, enabled in [([], True), (['--no-teeth'], False)]:
            with patch.dict(os.environ), patch('inference.decode_portrait', side_effect=LookupError) as load:
                with self.assertRaises(LookupError):
                    inference.main(['--stage', 'decode', '--image', 'face.png', '--case', 'test',
                                    '--output', 'unused', *switches])
                self.assertIs(load.call_args.args[0].teeth, enabled)

    def test_mismatched_counts_abort_and_remove_callback(self):
        runner = SimpleNamespace(model=SimpleNamespace())
        runner.run = lambda: runner.model.refine_gaussians(None, None, None, None, None, None)
        refine = Mock(return_value=(SimpleNamespace(xyz=[1, 2]), [1], [1, 2], {'gaussians': 2}))
        with patch.dict(sys.modules, {'scripts.dental': SimpleNamespace(refine_model=refine)}):
            with self.assertRaisesRegex(ValueError, 'skinning counts differ'):
                inference._run_decoder(runner, True)
        self.assertFalse(hasattr(runner.model, 'refine_gaussians'))

    def test_refine_once_before_all_views(self):
        infer = single_view_method()
        canonical = SimpleNamespace(xyz=np.zeros((3, 3)))
        refined = SimpleNamespace(xyz=np.zeros((5, 3)))
        points, bind = np.zeros((1, 3, 3)), np.arange(3)[None]
        lbs, dirs = np.zeros((1, 3, 5)), np.zeros((1, 3, 3, 400))
        flame = dict(betas=np.zeros((1, 300)), expr=np.zeros((1, 16, 100)))
        cameras = np.zeros((1, 16, 4, 4))
        renderer = Mock()
        renderer.forward_gs.return_value = [canonical], points, flame, None
        renderer.forward_animate_gs.return_value = {}
        model = SimpleNamespace(renderer=renderer, use_ar_embedding_as_condition=True, use_binding_as_condion=True,
                                forward_latent_points=Mock(return_value=(None, np.zeros((1, 1, 1)))),
                                downsample_ar=Mock())
        runner = SimpleNamespace(model=model)

        def run():
            result = infer(model, points, bind, lbs, dirs, np.zeros((1, 1, 3, 4, 4)), None, None,
                           cameras, cameras, np.zeros((1, 16, 3)), flame, Mock(), (802, 550))
            self.assertIs(result['cano_gs_lst'][0], canonical)

        runner.run = run
        for mode in ('auto', 'skipped', 'off'):
            expected = refined if mode == 'auto' else canonical
            count = len(expected.xyz)
            report = dict(dental_refinement=mode, gaussians=count)
            if mode == 'skipped':
                report.update(dental_reason='missing anchors')
            refine = Mock(return_value=(expected, np.zeros((count, 5)), np.zeros((count, 3, 400)), report))
            renderer.forward_animate_gs.reset_mock()
            with patch.dict(sys.modules, {'scripts.dental': SimpleNamespace(refine_model=refine)}):
                result = inference._run_decoder(runner, mode != 'off')
            self.assertEqual(result, report if mode != 'off' else {'dental_refinement': 'off'})
            self.assertFalse(hasattr(model, 'refine_gaussians'))
            self.assertEqual(refine.call_count, int(mode != 'off'))
            if mode != 'off':
                head, shape, indices, gs, weights, directions = refine.call_args.args
                self.assertIs(head, renderer.flame_model_new)
                self.assertIs(gs, canonical)
                self.assertEqual((shape.shape, indices.shape, weights.shape, directions.shape),
                                 ((300,), (3,), (3, 5), (3, 3, 400)))
            self.assertEqual(renderer.forward_animate_gs.call_count, 16)
            for call in renderer.forward_animate_gs.call_args_list:
                self.assertIs(call.args[0][0], expected)
                self.assertIs(call.args[1], points)
                self.assertIs(call.args[8], bind)
                self.assertEqual(call.kwargs['my_lbs_weights'].shape, (1, count, 5))
                self.assertEqual(call.kwargs['my_shapedirs_up'].shape, (1, count, 3, 400))
