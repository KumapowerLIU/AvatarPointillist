"""CPU-only regression tests for AR speed and predictor-feature comparisons."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from compare_ar_speed import compare


class CompareARSpeedTest(unittest.TestCase):
    stem = 'topk_1_topp_0.95_temp_0.0'

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / 'baseline'
        self.fast = Path(tmp.name) / 'candidate'
        self.export(self.base, elapsed=12.)
        self.export(self.fast)

    def export(self, directory, *, n=12, elapsed=8., cap=None, change_token=None,
               change_feature=None, truncate_feature=False, window=9600):
        directory.mkdir(exist_ok=True)
        cap = cap or n
        ids = np.array([[11168] * 4 + [1, 2, 3, 1024] * (1 + n // 4)], dtype='int64')
        features = np.zeros((1, ids.size - 1 - int(truncate_feature), 1024), dtype='float32')
        if change_token is not None:
            ids[0, change_token] += 1
        if change_feature is not None:
            features[0, -1, 3] = change_feature
        name = self.stem + '_embed.npy'
        np.save(directory / name, features)
        np.save(directory / (self.stem + '.npy'), ids)
        params = dict(seed=0, max_new_tokens=cap, window_size_effective=window,
                      temperature=0., topk=1, topp_argument=.95, topp_used=False,
                      eos_stop_enabled=True, eos_allowed_at_all_token_positions=False,
                      n_discrete_size=1024, num_faces=10144, global_min=[0.] * 3,
                      global_max=[1.] * 3, n_sample_points=8192)
        meta = dict(sample_id='148_EMO-1', status='complete', prompt_tokens=8,
                    prefix=dict(sha256='ab' * 32, prompt_tokens=8), prompt_mode='explicit_npy',
                    ar_feature_file=name, elapsed_seconds=elapsed, parameters=params,
                    generation=dict(actual_new_tokens=n, max_new_tokens=cap,
                                    stop_reason='eos' if n < cap else 'token_cap'))
        (directory / 'generation.json').write_text(json.dumps(meta))

    def test_complete(self):
        result = compare(self.base, self.fast)
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['speedup'], 1.5)
        self.assertEqual(result['feature_rows_compared'], 19)
        self.assertEqual(result['max_abs_feature_diff'], 0.)

    def test_shorter_candidate_and_final_partial_block(self):
        self.export(self.base, n=1040)
        self.export(self.fast, n=1024)
        with self.assertRaises(ValueError):
            compare(self.base, self.fast)
        short = compare(self.base, self.fast, prefix_only=True)
        self.assertEqual(short['status'], 'PASS')
        self.assertIsNone(short['speedup'])
        self.assertEqual(short['feature_rows_compared'], 1031)
        self.export(self.fast, n=1024, change_feature=-2.5)
        result = compare(self.base, self.fast, prefix_only=True)
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(result['first_feature_mismatch_zero_based'], [1030, 3])
        self.assertEqual(result['max_abs_feature_diff'], 2.5)

    def test_signed_zero_is_a_bit_mismatch(self):
        self.export(self.fast, change_feature=-0.)
        result = compare(self.base, self.fast)
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(result['max_abs_feature_diff'], 0.)
        self.assertFalse(result['features_bitwise_equal'])
        self.assertIsNone(result['speedup'])

    def test_changed_prompt_and_new_token(self):
        self.export(self.fast, change_token=5)
        result = compare(self.base, self.fast)
        self.assertFalse(result['prompt_equal'])
        self.assertEqual(result['first_token_mismatch_zero_based'], 5)
        self.export(self.fast, change_token=8)
        result = compare(self.base, self.fast)
        self.assertTrue(result['prompt_equal'])
        self.assertEqual(result['first_new_token_mismatch_one_based'], 1)

    def test_invalid_settings_and_shapes(self):
        for kwargs in [dict(truncate_feature=True), dict(window=8000),
                       dict(change_feature=np.nan), dict(n=8, cap=12)]:
            with self.subTest(**kwargs):
                self.export(self.fast, **kwargs)
                with self.assertRaises(ValueError):
                    compare(self.base, self.fast, prefix_only=True)

    def test_cli(self):
        cmd = [sys.executable, str(SCRIPTS / 'compare_ar_speed.py'), str(self.base), str(self.fast)]
        for n, extra, expected in [(8, [], 'INVALID'), (8, ['--prefix-only'], 'PASS'),
                                   (12, [], 'FAIL')]:
            self.export(self.fast, n=n, change_token=9 if n == 12 else None)
            run = subprocess.run(cmd + extra, capture_output=True, text=True)
            self.assertEqual(run.returncode, int(expected != 'PASS'), run.stderr)
            self.assertEqual(json.loads(run.stdout)['status'], expected)


if __name__ == '__main__':
    unittest.main()
