"""Small encoded fixtures exercise the media checker without model imports."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/check_validation_media.py'
SPEC = importlib.util.spec_from_file_location('check_validation_media', SCRIPT)
media = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(media)


class MediaContractTest(unittest.TestCase):
    def test_decoder_does_not_consume_parent_shell_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            movie = Path(tmp) / 'input.mp4'
            media.encode(movie, [np.zeros((64, 64, 3), np.uint8)] * 2, 20)
            probe = (
                'import sys; from pathlib import Path; import check_validation_media as m; '
                'm.decode(Path(sys.argv[1])); print(sys.stdin.read(), end="")'
            )
            sentinel = 'continue next stage\n'
            result = subprocess.run([sys.executable, '-c', probe, str(movie)], cwd=SCRIPT.parent,
                                    input=sentinel, text=True, capture_output=True, check=True)
            self.assertEqual(result.stdout, sentinel)

    def fixture(self, root, width):
        case = root / 'case'
        diagnostics = case / 'nested/diagnostics'
        videos = case / 'nested/videos/076'
        gen = videos / 'gen'
        diagnostics.mkdir(parents=True)
        gen.mkdir(parents=True)
        height = 64
        pixels = np.empty((32, height, width, 3), np.uint8)
        for timestep in range(2):
            for view in range(16):
                image = np.full((height, width, 3), 230, np.uint8)
                image[5:55, 30:width - 30] = [20 + 12 * view, 80 + 4 * view, 180 - 8 * view]
                image[12:30, 50 + timestep * 7:80 + timestep * 7] = [240, 100, 40]
                pixels[timestep * 16 + view] = image
        np.save(diagnostics / 'raw_rgb_float32.npy', pixels.astype(np.float32) / 255)
        (diagnostics / 'resolved_config.yaml').write_text('vis_ref: true\n')
        reference = np.full((height, width, 3), 250, np.uint8)
        reference[8:58, width // 3:2 * width // 3] = [70, 90, 130]
        grid = []
        for timestep in range(2):
            canvas = np.zeros((height * 4, width * 8, 3), np.uint8)
            for view in range(16):
                x, y = (view % 4) * 2 * width, (view // 4) * height
                canvas[y:y + height, x:x + width] = reference
                canvas[y:y + height, x + width:x + 2 * width] = pixels[timestep * 16 + view]
            grid.append(canvas)
        for view in range(16):
            media.encode(gen / f'gen_view_{view:02d}.mp4', [pixels[view], pixels[16 + view]], 20)
        media.encode(videos / '076_FREE_input_1.mp4', grid, 20)
        return case, root / 'review'

    def test_odd_and_even_render_widths(self):
        for width in (549, 550):
            with self.subTest(width=width), tempfile.TemporaryDirectory() as temporary:
                case, review = self.fixture(Path(temporary), width)
                result = media.verify(case, review)
                self.assertEqual(result['status'], 'PASS')
                self.assertEqual(result['single_view_image_count'], 32)
                self.assertEqual(len(result['videos']), 17)
                views = [item for item in result['videos'] if item['role'] == 'generated_view']
                self.assertTrue(all(item['padding_right'] == width % 2 for item in views))
                grid = next(item for item in result['videos'] if item['role'] == 'grid')
                self.assertEqual(grid['generated_panel_index'], 1)
                self.assertTrue(grid['reference']['present'])
                with media.Image.open(review / 'front.png') as image:
                    self.assertEqual(image.size, (width * 2, 90))
                self.assertEqual({item['path'] for item in result['review_artifacts']},
                                 {'front.png', 'side.png', 'contact.png', 'orbit.mp4'})
                self.assertTrue(all(len(item['sha256']) == 64 for item in result['review_artifacts']))

    def test_rejects_wrong_reference_flag(self):
        with tempfile.TemporaryDirectory() as temporary:
            case, review = self.fixture(Path(temporary), 550)
            next(case.rglob('resolved_config.yaml')).write_text('vis_ref: false\n')
            with self.assertRaisesRegex(ValueError, 'vis_ref=False disagrees'):
                media.verify(case, review)

    def test_rejects_swapped_camera(self):
        with tempfile.TemporaryDirectory() as temporary:
            case, review = self.fixture(Path(temporary), 549)
            first, last = next(case.rglob('gen_view_00.mp4')), next(case.rglob('gen_view_15.mp4'))
            first.write_bytes(last.read_bytes())
            with self.assertRaisesRegex(ValueError, 'Raw/encoded mismatch'):
                media.verify(case, review)


if __name__ == '__main__':
    unittest.main()
