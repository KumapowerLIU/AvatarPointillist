"""CPU artifact contracts include early EOS and report-only duplicates."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_output_audit import audit_duplicates, validate_fixed_output


class OutputAuditTest(unittest.TestCase):
    def test_early_eos_preserves_prefix_and_feature_offset(self):
        prompt = np.array([[11168] * 4 + [1, 2, 3, 1024]])
        contract = validate_fixed_output(prompt, (1, 7, 1024), prompt, 120000,
            {'actual_new_tokens': 0, 'stop_reason': 'eos'})
        self.assertEqual(contract['new_points'], 0)
        self.assertEqual(contract['decoder_feature_rows'], 4)
        with self.assertRaises(ValueError):
            validate_fixed_output(prompt, (1, 8, 1024), prompt, 120000,
                {'actual_new_tokens': 0, 'stop_reason': 'eos'})

    def test_duplicates_reported_not_trimmed(self):
        ids = np.array([[11168] * 4 + [1, 2, 3, 1024] * 3 + [1, 2, 3, 1025]])
        before = ids.copy()
        report = audit_duplicates(ids, 8)
        self.assertTrue(np.array_equal(ids, before))
        self.assertEqual(report['all']['duplicate_xyz_excess'], 3)
        self.assertEqual(report['all']['duplicate_xyz_binding_excess'], 2)
        self.assertEqual(report['all']['longest_identical_tuple_run'], 3)
        self.assertEqual(report['generated']['points'], 3)


if __name__ == '__main__':
    unittest.main()
