"""CPU checks for ring order and the fast_ar handoff. No CUDA or Triton required."""
from contextlib import redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


SRC = Path(__file__).resolve().parents[1] / 'avatarpointillist/argeometry/Transformer'


def load(name):
    spec = importlib.util.spec_from_file_location('_ar_test.' + name, SRC / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if torch is not None:
    # Keep the stubs local to this test module. No Triton kernel is compiled.
    language = SimpleNamespace(constexpr=int)
    with patch.dict(sys.modules, {
        'triton': SimpleNamespace(jit=lambda fn: fn, language=language),
        'triton.language': language,
        '_ar_test.decoder': SimpleNamespace(apply_rotary_pos_emb=None),
    }):
        fast = load('fast_window')
        generation = load('point_generation')


@unittest.skipIf(torch is None, 'requires CPU torch')
class RingTest(unittest.TestCase):
    def test_signed_zero(self):
        x = torch.zeros(2, dtype=torch.float32)
        self.assertTrue(fast.same_bits(x, x.clone()))
        self.assertFalse(fast.same_bits(x, -x))
        self.assertFalse(fast.same_bits(x, x.double()))
        self.assertFalse(fast.same_bits(x, x[None]))

    def test_reset_and_step_across_wrap(self):
        # Keep actual head and cross-cache shapes but use an 8-row self cache.
        ring = fast.FastWindow.__new__(fast.FastWindow)
        ring.window, ring.device = 8, torch.device('cpu')
        ring.start = torch.zeros((), dtype=torch.int32)
        ring.rings = [tuple(torch.empty(1, 16, 8, 64) for _ in range(2)) for _ in range(24)]
        ring.cross = []
        ring.token = torch.zeros(1, 1, dtype=torch.long)
        identity = lambda x: x
        # Omit attention blocks. The real _forward still advances the ring offset.
        ring.net = SimpleNamespace(token_emb=identity, post_emb_norm=identity, emb_dropout=identity,
                                   project_emb=identity, to_logits=identity,
                                   attn_layers=SimpleNamespace(layers=[], final_norm=identity))
        layers = []
        for i in range(24):
            rows = torch.arange(7, dtype=torch.float32)[None, None, :, None] + 100 * i
            history = tuple((rows + j * 10).expand(1, 16, 7, 64) for j in range(2))
            cond = tuple(torch.tensor(float(i + j)).expand(1, 16, 514, 64) for j in range(2))
            layers.extend([SimpleNamespace(layer_type='a', cached_kv=history),
                           SimpleNamespace(layer_type='c', cached_kv=cond)])
        cache = SimpleNamespace(attn_intermediates=layers)
        for invalid in (-1, 8):
            with self.assertRaises(ValueError):
                ring.reset(cache, invalid)
        ring.reset(cache, start=0)
        pointers = [t.data_ptr() for pair in ring.cross for t in pair]
        self.assertNotEqual(pointers[0], layers[1].cached_kv[0].data_ptr())
        ring.cross[0][0].fill_(-1.)
        ring.reset(cache, start=6)
        self.assertEqual(pointers, [t.data_ptr() for pair in ring.cross for t in pair])
        self.assertEqual(float(ring.cross[0][0][0, 0, 0, 0]), 0.)

        def replay():
            # Emulate the raw KV write in the only slot outside the 7-row history.
            slot = (int(ring.start) - 1) % 8
            for pair in ring.rings:
                for t in pair:
                    t[:, :, slot].fill_(float(ring.token.item()))
            ring.outputs = ring._forward()

        ring.graph = SimpleNamespace(replay=replay)
        for step in range(11):
            token = torch.tensor([[3000 + step]])
            ring.step(token)
            self.assertEqual(int(ring.start), (7 + step) % 8)
            for layer in layers[::2]:
                layer.cached_kv = tuple(torch.cat((t[:, :, -7:], torch.full_like(t[:, :, :1],
                                        token.item())), dim=2) for t in layer.cached_kv)
            self.assertTrue(ring.matches_cache(cache))
        ring.rings[-1][1][0, 0, 0, 0] += 1
        with redirect_stdout(io.StringIO()):
            self.assertFalse(ring.matches_cache(cache))


def outputs(ids):
    logits = torch.zeros(1, 1, 4)
    logits[0, 0, (int(ids[0, -1]) + 1) % 4] = 1.
    return logits, ids.float().unsqueeze(-1)


class Eager:
    can_cache_kv = can_cache_kv_outside_max_seq_len = True
    calls = 0

    def __call__(self, ids, *, cache, **kwargs):
        self.calls += 1
        return outputs(ids if cache is None else ids[:, -1:]), SimpleNamespace(attn_intermediates=[])


class FakeGraph:
    def __init__(self, net, cache, token, start):
        self.net = net
        net.start = start
        net.replays = 0

    def step(self, token):
        self.net.replays += 1
        logits, emb = outputs(token)
        if self.net.corrupt and self.net.replays == 8:
            emb.neg_()
        return logits, emb

    def matches_cache(self, cache):
        return True


@unittest.skipIf(torch is None, 'requires CPU torch')
class FastGenerationTest(unittest.TestCase):
    def setUp(self):
        self.owner = SimpleNamespace(net=Eager(), max_seq_len=9600, dino_embedder=lambda x: x,
                                     process_point_feature_michelangelo=lambda x, y: x)
        self.owner.net.corrupt = False

    def generate(self, temperature=0., fast_ar=True):
        prompt = torch.arange(9596).remainder(4)[None]
        cond = torch.zeros(1, 1, 1)
        return generation.generate_points(
            self.owner, prompt, 16, temperature=temperature, eos_token=None,
            filter_logits_fn=None, filter_kwargs={}, type2mask=torch.zeros(4, 4),
            face_features=cond, pc_feature=cond, shape_latents=cond,
            progress=lambda x: x, fast_ar=fast_ar)

    @patch.dict(os.environ, {'AP_AR_GRAPH': '0'})
    def test_cpu_rejected_only_when_requested(self):
        with self.assertRaisesRegex(ValueError, 'greedy CUDA'):
            self.generate()
        self.generate(fast_ar=False)
        self.assertEqual(self.owner.net.calls, 16)

    def test_fast_requires_greedy_and_exclusive_graph(self):
        with patch.object(torch.Tensor, 'is_cuda', True):
            for temp, graph in ((.1, '0'), (0., '1')):
                with patch.dict(os.environ, {'AP_AR_GRAPH': graph}):
                    with self.assertRaisesRegex(ValueError, 'greedy CUDA'):
                        self.generate(temperature=temp)
        self.assertEqual(self.owner.net.calls, 0)

    @patch.dict(os.environ, {'AP_AR_GRAPH': '0'})
    def test_eight_exact_checks_before_replay_only(self):
        with patch.object(torch.Tensor, 'is_cuda', True), patch.dict(
                sys.modules, {'_ar_test.fast_window': fast}), patch.object(fast, 'FastWindow', FakeGraph):
            ids, emb = self.generate()
        self.assertEqual(self.owner.net.start, 9598)
        self.assertEqual(self.owner.net.replays, 12)
        self.assertEqual(self.owner.net.calls, 4 + 8)
        self.assertEqual(self.owner.last_generation_info['fast_ar_exact_steps'], 8)
        self.assertTrue(torch.equal(ids[0], torch.arange(9612).remainder(4)))
        self.assertTrue(torch.equal(emb[:, :, 0], ids[:, :-1].float()))

    @patch.dict(os.environ, {'AP_AR_GRAPH': '0'})
    def test_last_check_rejects_changed_feature(self):
        self.owner.net.corrupt = True
        with patch.object(torch.Tensor, 'is_cuda', True), patch.dict(
                sys.modules, {'_ar_test.fast_window': fast}), patch.object(fast, 'FastWindow', FakeGraph):
            with self.assertRaisesRegex(RuntimeError, 'mismatch'):
                self.generate()
        self.assertEqual(self.owner.net.replays, 8)


if __name__ == '__main__':
    unittest.main()
