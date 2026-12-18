"""CPU-only guard/aliasing tests; CUDA capture correctness remains untested."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import unittest
import torch

source = Path(__file__).resolve().parents[1] / 'avatarpointillist/argeometry/Transformer/full_window_graph.py'
spec = importlib.util.spec_from_file_location('full_window_graph', source)
graph = importlib.util.module_from_spec(spec)
spec.loader.exec_module(graph)


@dataclass
class Inter:
    layer_type: str
    cached_kv: object


@dataclass
class Cache:
    cache_length: int
    attn_intermediates: list


def cache():
    return Cache(99, [Inter('a', (torch.ones(1, 2, 7, 4), torch.ones(1, 2, 7, 4))),
                      Inter('c', (torch.ones(1, 2, 3, 4), torch.ones(1, 2, 3, 4)))])


class GraphGuardTest(unittest.TestCase):
    def test_staging_copies_self_and_cross_without_aliasing(self):
        original = cache()
        staged = graph.clone_cache_inputs(original)
        for inter in original.attn_intermediates:
            for value in inter.cached_kv:
                value.add_(5)
        self.assertEqual(float(staged.attn_intermediates[0].cached_kv[0].max()), 1.)
        graph.copy_cache_inputs(staged, original)
        for inter in staged.attn_intermediates:
            self.assertEqual(float(inter.cached_kv[0].max()), 6.)

    def test_generator_truncation_cannot_mutate_graph_output_objects(self):
        captured = ((torch.zeros(1, 1, 12), torch.zeros(1, 1, 8)), cache())
        public = graph.fresh_output_containers(captured)
        public[1].cache_length = 100
        public[1].attn_intermediates[0].cached_kv = [v[..., -2:, :] for v in
                                                  public[1].attn_intermediates[0].cached_kv]
        self.assertEqual(captured[1].cache_length, 99)
        self.assertEqual(captured[1].attn_intermediates[0].cached_kv[0].shape[-2], 7)

    def test_comparison_checks_features_and_cross_kv(self):
        left = ((torch.zeros(1, 1, 12), torch.zeros(1, 1, 8)), cache())
        right = ((torch.zeros(1, 1, 12), torch.zeros(1, 1, 8)), cache())
        self.assertTrue(graph.exact_outputs_equal(left, right))
        right[1].attn_intermediates[1].cached_kv[0][0, 0, 0, 0] += 1
        self.assertFalse(graph.exact_outputs_equal(left, right))
        right = ((torch.zeros(1, 1, 12), torch.ones(1, 1, 8)), cache())
        self.assertFalse(graph.exact_outputs_equal(left, right))

    def test_cpu_never_calls_cuda_or_enables_replay(self):
        class Net:
            def __call__(self, x, **kwargs):
                return x
        x = torch.ones(1, 8, dtype=torch.long)
        candidate = graph.FullWindowGraphStep(Net(), window_size=8)
        self.assertIs(candidate.step(x, context=torch.zeros(1, 3, 4), cache=cache()), x)
        with self.assertRaises(RuntimeError):
            candidate.enable_replay()
        self.assertFalse(candidate.active)


if __name__ == '__main__':
    unittest.main()
