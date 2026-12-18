"""CPU checks of real legacy-vs-buffer loops, window rollover and EOS alignment."""
import ast
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'avatarpointillist/argeometry/Transformer'
spec = importlib.util.spec_from_file_location('point_generation', SRC / 'point_generation.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

# Execute the actual legacy function without importing optional vision modules.
tree = ast.parse((SRC / 'autoregressive_wrapper.py').read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'AutoregressiveWrapper')
fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'generate')
fn.decorator_list = []
ns = dict(os=os, torch=torch, F=torch.nn.functional, tqdm=lambda x: x,
          exists=lambda x: x is not None, top_k=lambda x, **kw: x,
          pack=lambda xs, _: (xs[0], None), unpack=lambda x, ps, _: (x,))
legacy_tree = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), fn], type_ignores=[])
exec(compile(ast.fix_missing_locations(legacy_tree), 'legacy_generate', 'exec'), ns)


class Net:
    can_cache_kv = can_cache_kv_outside_max_seq_len = True

    def __init__(self, eos_step=None, interior_eos=False):
        self.calls = []
        self.eos_step, self.interior_eos = eos_step, interior_eos

    def __call__(self, x, *, cache, **kwargs):
        step = len(self.calls)
        cached = 0 if cache is None else cache.attn_intermediates[0].cached_kv[0].shape[-2]
        self.calls.append((x.shape[1], cached, int(x[0, 0]), int(x[0, -1])))
        emb = x.float().unsqueeze(-1).repeat(1, 1, 7) if cache is None else x[:, -1:].float().unsqueeze(-1).repeat(1, 1, 7)
        logits = torch.arange(12, dtype=torch.float32).reshape(1, 1, 12).expand(1, emb.shape[1], 12).clone() / 20
        logits[..., step % 4 + 1] += 4
        if step == self.eos_step or (self.interior_eos and step % 4 != 0):
            logits[..., 10] = 100
        # EOS normally loses; this also exercises stochastic decoding without it.
        elif self.eos_step is None:
            logits[..., 10] = -100
        size = x.shape[1] if cache is None else cached + 1
        kv = torch.zeros(1, 1, size, 1)
        inter = SimpleNamespace(layer_type='a', cached_kv=[kv, kv])
        cross = SimpleNamespace(layer_type='c', cached_kv=[torch.zeros(1, 1, 3, 1)])
        return (logits, emb), SimpleNamespace(attn_intermediates=[inter, cross])


def owner(**kwargs):
    return SimpleNamespace(net=Net(**kwargs), max_seq_len=9600, pad_value=11,
                           dino_embedder=lambda x: x,
                           process_point_feature_michelangelo=lambda x, y: x)


def generate(obj, n, *, eos=None, temperature=0., prompt_len=8, legacy=False):
    prompt = torch.arange(prompt_len).remainder(9).reshape(1, -1)
    cond = torch.zeros(1, 2, getattr(obj, 'cond_dim', 3))
    mask = torch.zeros(n if legacy else 4, 12)
    if eos is None:
        mask[:, 10] = float('-inf')
    kwargs = dict(eos_token=eos, temperature=temperature, filter_logits_fn=lambda x, **kw: x,
                  filter_kwargs={}, type2mask=mask, face_features=cond, pc_feature=cond, shape_latents=cond)
    if legacy:
        with patch.dict(os.environ, {'AP_AR_FIX': '0'}):
            return ns['generate'](obj, prompt, n, **kwargs)
    return module.generate_points(obj, prompt, n, progress=lambda x: x, **kwargs)


class PointGenerationTest(unittest.TestCase):
    def test_real_transformer_rotary_cache_rollover(self):
        modules = {}
        for name in ('decoder', 'transformerwarper'):
            spec = importlib.util.spec_from_file_location('ar_test_' + name, SRC / (name + '.py'))
            loaded = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = loaded
            spec.loader.exec_module(loaded)
            modules[name] = loaded
        torch.manual_seed(16)
        net = modules['transformerwarper'].TransformerWrapper(
            num_tokens=12, max_seq_len=16,
            attn_layers=modules['decoder'].Decoder(dim=16, depth=1, heads=2,
                attn_dim_head=8, cross_attend=True, rotary_pos_emb=True,
                attn_flash=False, use_rmsnorm=True)).eval()
        obj = owner()
        obj.net, obj.max_seq_len, obj.cond_dim = net, 16, 16
        with torch.no_grad():
            old = generate(obj, 40, legacy=True)
            new = generate(obj, 40)
        for actual, expected in zip(new, old):
            self.assertTrue(torch.equal(actual, expected))

    def test_exact_legacy_across_9600_rollover(self):
        a, b = owner(), owner()
        old = generate(a, 9608, legacy=True)
        new = generate(b, 9608)
        for actual, expected in zip(new, old):
            self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(a.net.calls, b.net.calls)
        self.assertEqual(b.net.calls[-1][:2], (9600, 9599))
        self.assertEqual(new[1].shape[1], new[0].shape[1] - 1)

    def test_seeded_sampling_preserved(self):
        torch.manual_seed(123)
        old = generate(owner(), 32, temperature=0.7, legacy=True)
        torch.manual_seed(123)
        new = generate(owner(), 32, temperature=0.7)
        for actual, expected in zip(new, old):
            self.assertTrue(torch.equal(actual, expected))

    def test_eos_only_between_points_and_predictor_alignment(self):
        for step in (0, 4, 12):
            with self.subTest(step=step):
                obj = owner(eos_step=step, interior_eos=True)
                ids, emb = generate(obj, 16, eos=10)
                self.assertEqual(ids.shape[1], 8 + step)
                self.assertFalse(bool((ids == 10).any()))
                self.assertEqual(emb.shape[1], ids.shape[1] - 1)
                self.assertEqual((emb.shape[1] - 3) % 4, 0)
                # Predictor positions, including prompt, are unchanged.
                self.assertTrue(torch.equal(emb[0, :, 0], ids[0, :-1].float()))
                self.assertEqual(obj.last_generation_info['forward_calls'], step + 1)
                self.assertEqual(obj.last_generation_info['stop_reason'], 'eos')

    def test_cap_and_interior_eos_suppression(self):
        obj = owner(eos_step=99, interior_eos=True)
        ids, emb = generate(obj, 16, eos=10)
        self.assertEqual(ids.shape[1], 24)
        self.assertFalse(bool((ids == 10).any()))
        self.assertEqual(obj.last_generation_info['stop_reason'], 'token_cap')


if __name__ == '__main__':
    unittest.main()
