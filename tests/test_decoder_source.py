"""Ensure that a new case cannot silently select archived geometry or features."""
import json
from pathlib import Path
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import inference_support as cases


class DecoderSourceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = self.root/'new'
        self.old = self.root/'old'/'076_FREE'
        self.make_ar(self.old)

    def make_ar(self, directory):
        directory.mkdir(parents=True)
        (directory/'generation.json').write_text('{}')
        (directory/(cases.STEM+'_embed.npy')).write_bytes(b'features')

    def test_no_implicit_archive_or_traversal(self):
        with self.assertRaises(FileNotFoundError):
            cases.decoder_source('076_FREE', self.run)
        for case in ('', '..', '../old', '/tmp'):
            with self.assertRaises(ValueError):
                cases.decoder_source(case, self.run)

    def test_explicit_run_all_cases(self):
        for case in ('076_FREE','new_head'):
            ar = self.run/'ar'/case
            self.make_ar(ar)
            self.assertEqual(cases.decoder_source(case, self.run), (self.run,ar))

    def test_reject_missing_or_linked_candidate(self):
        ar = self.run/'ar'/'076_FREE'
        ar.parent.mkdir(parents=True)
        ar.symlink_to(self.old, target_is_directory=True)
        with self.assertRaises(ValueError):
            cases.decoder_source('076_FREE', self.run)

    def test_refuse_archived_feature_symlink_inside_new_ar(self):
        ar = self.run/'ar'/'076_FREE'
        self.make_ar(ar)
        feature = ar/(cases.STEM+'_embed.npy')
        feature.unlink()
        feature.symlink_to(self.old/feature.name)
        with self.assertRaises(ValueError):
            cases.decoder_source('076_FREE', self.run)

    def test_cached_geometry_requires_current_features(self):
        ar = self.run/'ar'/'076_FREE'
        self.make_ar(ar)
        geometry = self.run/'geometry'/'076_FREE'/'stable'
        geometry.mkdir(parents=True)
        path = geometry/(cases.STEM+'_embed.npy')
        path.symlink_to(self.old/path.name)
        with self.assertRaises(ValueError):
            cases.check_feature_source(geometry, ar)
        path.unlink()
        path.symlink_to(ar/path.name)
        cases.check_feature_source(geometry, ar)

    def test_old_receipt_not_overwritten(self):
        ar = self.run/'ar'/'076_FREE'
        self.make_ar(ar)
        receipt = self.run/'076_FREE-ar.json'
        receipt.write_text(json.dumps({'source':str(self.old)}))
        with self.assertRaises(ValueError):
            cases.decoder_source('076_FREE',self.run)
        self.assertEqual(json.loads(receipt.read_text())['source'], str(self.old))


if __name__ == '__main__':
    unittest.main()
