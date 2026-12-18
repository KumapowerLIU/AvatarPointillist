"""CPU regression tests for delayed height correction in cached point generation."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


SRC = Path(__file__).resolve().parents[1] / 'avatarpointillist/argeometry/Transformer'
spec = importlib.util.spec_from_file_location('point_generation', SRC / 'point_generation.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

PREFIX_POINTS, PROMPT, WINDOW = 249, 1000, 9600
FACE, BOS, EOS = 1024, 1025, 1026


class ScriptedNet:
    """K is the input history and V its absolute positions, including after a slide."""
    can_cache_kv = can_cache_kv_outside_max_seq_len = True

    def __init__(self, case, heights, alternatives, eos):
        self.case, self.heights, self.alternatives, self.eos = case, heights, alternatives, eos
        self.positions = torch.arange(PROMPT + 4 * len(heights))
        self.calls = []
        # Make accidental truncation observable even if the retained prefix is long.
        self.cross = [torch.full((1, 1, WINDOW + 1, 1), i) for i in (7, 13)]

    def __call__(self, x, *, cache, **kwargs):
        length = PROMPT if cache is None else cache.cache_length + 1
        step = length - PROMPT
        self.calls.append(step)
        self.case.assertEqual(x.shape, (1, min(length, WINDOW)))
        pos = self.positions[length - x.shape[1]:length]
        if cache is not None:
            for layer in cache.attn_intermediates:
                k, v = layer.cached_kv
                if layer.layer_type == 'a':
                    self.case.assertTrue(torch.equal(k.flatten(), x[0, :-1]))
                    self.case.assertTrue(torch.equal(v.flatten(), pos[:-1]))
                else:
                    self.case.assertTrue(torch.equal(k, self.cross[0]))
                    self.case.assertTrue(torch.equal(v, self.cross[1]))

        # Clone the tokens so a rewrite in the output buffer cannot fix stale KV.
        kv = [x.clone().view(1, 1, -1, 1), pos.view(1, 1, -1, 1)]
        layers = [SimpleNamespace(layer_type=t, cached_kv=list(kv if t == 'a' else self.cross))
                  for t in ('a', 'c', 'a', 'c')]
        rows = PROMPT if cache is None else 1
        emb = torch.stack((x[0, -rows:], pos[-rows:]), dim=-1)[None].float()
        logits = torch.full((1, 1, EOS + 1), -torch.inf)
        j, slot = divmod(step, 4)
        if slot == 0 and j == self.eos:
            token = EOS
        elif slot == 1:
            token = self.heights[j]
            if j in self.alternatives:
                prev = int(x[0, -4])
                # Higher-scoring decoys just outside each endpoint of the repair mask.
                logits[0, 0, [prev - 2, prev + 25]] = 2.
                logits[0, 0, self.alternatives[j]] = 1.
        else:
            # Z depends on Y, so stale continuation tokens cannot pass the oracle.
            token = (j % 1024, None, (int(x[0, -1]) + 9) % 1024, FACE)[slot]
        logits[0, 0, token] = 3.
        return (logits, emb), SimpleNamespace(cache_length=length, attn_intermediates=layers)


class HeightRollbackTest(unittest.TestCase):
    def generate(self, heights, alternatives=None, *, enabled=True, eos=None,
                 temperature=0., window=WINDOW):
        net = ScriptedNet(self, heights, alternatives or {}, eos)
        owner = SimpleNamespace(net=net, max_seq_len=window, dino_embedder=lambda x: x,
                                process_point_feature_michelangelo=lambda x, y: x)
        prompt = torch.tensor([[BOS] * 4 + [1, 256, 3, FACE] * PREFIX_POINTS])
        cond = torch.zeros(1, 2, 3)
        mask = torch.full((4, EOS + 1), -torch.inf)
        mask[:3, :FACE] = mask[3, FACE] = mask[0, EOS] = 0.
        progress = []

        def track(steps):
            for step in steps:
                progress.append(step)
                yield step

        ids, emb = module.generate_points(
            owner, prompt, 4 * len(heights), eos_token=EOS, temperature=temperature,
            filter_logits_fn=None, filter_kwargs={}, type2mask=mask, face_features=cond,
            pc_feature=cond, shape_latents=cond, progress=track, height_rollback=enabled)
        info = owner.last_generation_info
        n = 4 * (len(heights) if eos is None else eos)
        self.assertEqual(progress, list(range(n + int(eos is not None))))
        self.assertEqual(info['forward_calls'], len(net.calls))
        self.assertEqual(info['actual_new_tokens'], n)
        self.assertEqual(info['stop_reason'], 'token_cap' if eos is None else 'eos')
        self.assertEqual(ids.shape[1], PROMPT + n)
        self.assertTrue(torch.equal(ids[:, :PROMPT], prompt))
        self.assertTrue(torch.equal(emb[0, :, 0], ids[0, :-1].float()))
        self.assertTrue(torch.equal(emb[0, :, 1], torch.arange(PROMPT + n - 1).float()))
        return ids, emb, info

    def check_replay(self, heights, alternatives, starts, eos=None):
        ids, emb, info = self.generate(heights, alternatives, eos=eos)
        # Independent one-pass oracle emits the desired Y tokens on the first try.
        forced = list(heights)
        for j, y in alternatives.items():
            forced[j] = y
        ref_ids, ref_emb, ref = self.generate(forced, enabled=False, eos=eos)
        self.assertTrue(torch.equal(ids, ref_ids))
        self.assertTrue(torch.equal(emb, ref_emb))
        self.assertEqual(info['forward_calls'], ref['forward_calls'] + 61 * len(starts))
        report = info['height_rollback']
        self.assertEqual([e['point'] for e in report['rewinds']], [PREFIX_POINTS + j for j in starts])
        self.assertEqual([(e['point'], e['selected']) for e in report['changes']],
                         [(PREFIX_POINTS + j, y) for j, y in sorted(alternatives.items())])

    def test_adjacent_repairs_both_directions_last_candidate_then_window_slide(self):
        ys = [256] * 2160
        ys[330:346] = [700, 256] + [700] * 14
        ys[346:362] = [20] * 16
        ys[1999:2015] = [700] * 16
        # First selection hits prev+24, then the unmodified -24 step is legal.
        fixes = {330: 280, **{j: 256 for j in range(332, 346)}}
        fixes.update({j: 255 - (j - 346) for j in range(346, 362)})
        fixes.update({j: 256 for j in range(1999, 2015)})
        self.check_replay(ys, fixes, [330, 346, 1999])

    def test_outside_range_isolated_spike_and_legitimate_steps_are_unchanged(self):
        ys = [256] * 329 + [512] * 31 + [640] * 72 + [711] * (2000 - 432) + [920] * 16
        ys[400] = 1010
        self.check_replay(ys, {}, [])

    def test_even_median_and_eos_during_or_after_confirmation(self):
        ys = [256] * 330 + [384] * 8 + [385] * 8 + [256] * 4
        self.check_replay(ys, {}, [], eos=345)
        # 128.5 bins exceeds the threshold, whereas a lower median would miss it.
        self.check_replay(ys, {j: 256 for j in range(330, 346)}, [330], eos=346)

    def test_reject_unsupported_decoding_or_empty_repair_set(self):
        ys = [256] * 330 + [700] * 16
        with self.assertRaises(ValueError):
            self.generate(ys, temperature=.7)
        with self.assertRaises(ValueError):
            self.generate(ys, window=PROMPT + 4 * len(ys) - 1)
        with self.assertRaisesRegex(RuntimeError, 'No valid Y'):
            self.generate(ys)

    @patch.multiple(module._HeightRollback, start=16, end=17)
    def test_rotary_transformer_replay_matches_one_pass_through_window_slide(self):
        def load(name):
            spec = importlib.util.spec_from_file_location('height_test_' + name, SRC / (name + '.py'))
            loaded = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = loaded
            self.addCleanup(sys.modules.pop, spec.name, None)
            spec.loader.exec_module(loaded)
            return loaded

        decoder, wrapper = load('decoder'), load('transformerwarper')
        prompt = torch.arange(8)[None]
        # Confirm at point 31, rewind to 16, then slide for another four points.
        window = prompt.shape[1] + 4 * 32
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(16)
            net = wrapper.TransformerWrapper(
                num_tokens=256, max_seq_len=window,
                attn_layers=decoder.Decoder(dim=16, depth=1, heads=2, attn_dim_head=8,
                                            cross_attend=True, rotary_pos_emb=True,
                                            attn_flash=False, use_rmsnorm=True)).eval()
            cond = torch.randn(1, 3, 16)
        owner = SimpleNamespace(net=net, max_seq_len=window, dino_embedder=lambda x: x,
                                process_point_feature_michelangelo=lambda x, y: x)

        def run(replay):
            def control_y(_net, _inputs, outputs):
                (logits, _emb), cache = outputs
                j, slot = divmod(cache.cache_length - prompt.shape[1], 4)
                if slot == 1:
                    # Only steer Y. Keep real model predictions for X, Z, binding,
                    # and all the predictor rows and cached attention tensors.
                    logits[:, -1].fill_(-torch.inf)
                    logits[:, -1, 32] = 1.
                    if replay and 16 <= j < 32:
                        logits[:, -1, 224] = 2.

            with net.register_forward_hook(control_y):
                return module.generate_points(
                    owner, prompt, 4 * 36, eos_token=None, temperature=0.,
                    filter_logits_fn=None, filter_kwargs={}, type2mask=torch.zeros(4, 256),
                    face_features=cond, pc_feature=cond, shape_latents=cond,
                    progress=iter, height_rollback=replay)

        ref_ids, ref_emb = run(False)
        ids, emb = run(True)
        info = owner.last_generation_info
        self.assertEqual(info['forward_calls'], 4 * 36 + 61)
        self.assertEqual(len(info['height_rollback']['changes']), 16)
        self.assertEqual(emb.shape, (1, window + 15, 16))
        self.assertTrue(torch.equal(ids, ref_ids))
        self.assertTrue(torch.equal(emb, ref_emb))


if __name__ == '__main__':
    unittest.main()
