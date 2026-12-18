import json
from pathlib import Path
import tempfile
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from inference_support import valid_media, sha, verify_pose_sources


class ReviewTests(unittest.TestCase):
    def test_refuse_stale_or_incomplete_pose(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'shape.npz'
            source.write_bytes(b'v0')
            rows=[dict(variant=k,frame=i,pose=i//16,mae=.0001)
                  for k in ('raw','clean') for i in (0,8,10,16,24,26)]
            report=dict(source_paths={'shape':str(source)},shape_sha256=sha(source),cpu_cuda_comparisons=rows)
            verify_pose_sources(report,{'shape':source})
            for bad in (rows[:-1]+rows[:1],rows[:-1]+[dict(rows[-1],mae=float('nan'))]):
                with self.assertRaises(ValueError):
                    verify_pose_sources(dict(report,cpu_cuda_comparisons=bad),{'shape':source})
            source.write_bytes(b'v1')
            with self.assertRaises(ValueError):
                verify_pose_sources(report,{'shape':source})

    def test_guard_rechecks_incomplete_and_changed_media(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            src,review=root/'case',root/'review'
            src.mkdir()
            review.mkdir()
            manifest=review/'media.json'
            for value in ('{"status":"FAILED"}','{'):
                manifest.write_text(value)
                self.assertFalse(valid_media(src,review))
            def mk(base,name):
                path=base/name
                path.write_text(name)
                return dict(path=name,sha256=sha(path))
            data=dict(status='PASS',video_count=17,single_view_image_count=32,raw_rgb=mk(src,'float'),
                      videos=[mk(src,str(i)) for i in range(17)],
                      review_artifacts=[mk(review,str(i)) for i in range(4)])
            manifest.write_text(json.dumps(data))
            self.assertTrue(valid_media(src,review))
            (src/'1').write_text('different')
            self.assertFalse(valid_media(src,review))
            (src/'1').write_text('1')
            (review/'3').unlink()
            self.assertFalse(valid_media(src,review))
