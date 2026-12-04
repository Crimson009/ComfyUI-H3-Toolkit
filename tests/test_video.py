"""Tests for the video category. Run from the project root with:  python -m unittest discover -s tests -v

The mosaic helpers only need numpy. The node tests also need torch. No ComfyUI is required.
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from h3_toolkit.video import mosaic  # noqa: E402

try:
    import torch  # noqa: E402
    from h3_toolkit.video import nodes  # noqa: E402
except Exception:  # pragma: no cover
    torch = None
    nodes = None


class GridTests(unittest.TestCase):
    def test_parse_grid(self):
        self.assertEqual(mosaic.parse_grid("3x3"), (3, 3))
        self.assertEqual(mosaic.parse_grid("2x4"), (2, 4))
        self.assertEqual(mosaic.parse_grid("4X2"), (4, 2))

    def test_parse_grid_rejects_bad_values(self):
        for bad in ("3", "axb", "0x3", "3x0", ""):
            with self.assertRaises(ValueError, msg=bad):
                mosaic.parse_grid(bad)

    def test_presets_are_all_valid(self):
        for preset in mosaic.GRID_PRESETS:
            rows, cols = mosaic.parse_grid(preset)
            self.assertGreaterEqual(rows * cols, 4)


class ViewIndicesTests(unittest.TestCase):
    def test_evenly_spaced_over_one_turn(self):
        self.assertEqual(mosaic.view_indices(16, 8), [0, 2, 4, 6, 8, 10, 12, 14])

    def test_no_duplicate_at_the_loop(self):
        # the last view must not be the first frame again: the turn ends one step before the clip ends
        idx = mosaic.view_indices(90, 9)
        self.assertEqual(idx[0], 0)
        self.assertLess(idx[-1], 90)
        self.assertEqual(len(set(idx)), 9)

    def test_uneven_length_stays_in_range_and_sorted(self):
        idx = mosaic.view_indices(100, 9)
        self.assertEqual(idx, sorted(idx))
        self.assertTrue(all(0 <= i < 100 for i in idx))
        self.assertEqual(len(set(idx)), 9)

    def test_single_frame_repeats_it(self):
        self.assertEqual(mosaic.view_indices(1, 4), [0, 0, 0, 0])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            mosaic.view_indices(0, 4)
        with self.assertRaises(ValueError):
            mosaic.view_indices(10, 0)


def _always_good(i):
    return 0.0, True


class SharpnessTests(unittest.TestCase):
    def test_blurred_frame_scores_lower(self):
        rng = np.random.default_rng(0)
        sharp = rng.random((40, 40)).astype(np.float32)
        blurred = sharp.copy()
        for _ in range(3):  # repeated 3x3 box blur
            padded = np.pad(blurred, 1, mode="edge")
            blurred = sum(padded[dy:dy + 40, dx:dx + 40] for dy in range(3) for dx in range(3)) / 9.0
        self.assertGreater(mosaic.sharpness(sharp), 5 * mosaic.sharpness(blurred))

    def test_flat_frame_has_no_sharpness(self):
        self.assertEqual(mosaic.sharpness(np.full((10, 10), 0.5, dtype=np.float32)), 0.0)

    def test_exposure(self):
        self.assertTrue(mosaic.exposure_ok(np.full((4, 4), 0.5, dtype=np.float32)))
        self.assertFalse(mosaic.exposure_ok(np.zeros((4, 4), dtype=np.float32)))
        self.assertFalse(mosaic.exposure_ok(np.ones((4, 4), dtype=np.float32)))


class SelectViewsTests(unittest.TestCase):
    def test_window_zero_gives_evenly_spaced_frames(self):
        self.assertEqual(mosaic.select_views(24, 4, 0, _always_good), mosaic.view_indices(24, 4))

    def test_picks_sharpest_frame_in_window(self):
        def quality(i):
            return (1.0 if i == 8 else 0.0), True
        # targets 0, 6, 12, 18: the window of view 2 (target 6, +/-3) contains frame 8
        chosen = mosaic.select_views(24, 4, 3, quality)
        self.assertEqual(chosen[1], 8)

    def test_avoids_badly_exposed_frame(self):
        def quality(i):
            if i == 7:
                return 10.0, False  # very sharp but overexposed
            return (1.0 if i == 5 else 0.0), True
        chosen = mosaic.select_views(24, 4, 1, quality)  # window of target 6 is 5, 6, 7
        self.assertEqual(chosen[1], 5)

    def test_falls_back_when_whole_window_is_badly_exposed(self):
        def quality(i):
            return (2.0 if i == 7 else 0.0), False
        chosen = mosaic.select_views(24, 4, 1, quality)
        self.assertEqual(chosen[1], 7)

    def test_order_and_uniqueness_with_large_window(self):
        def quality(i):
            return float((i * 37) % 11), True
        chosen = mosaic.select_views(30, 5, 10, quality)
        self.assertEqual(len(chosen), 5)
        self.assertEqual(chosen, sorted(chosen))
        self.assertEqual(len(set(chosen)), 5)
        self.assertTrue(all(0 <= i < 30 for i in chosen))

    def test_edges_stay_in_range(self):
        chosen = mosaic.select_views(20, 4, 5, _always_good)
        self.assertGreaterEqual(chosen[0], 0)
        self.assertLessEqual(chosen[-1], 19)


class StartToEndTests(unittest.TestCase):
    def test_indices_include_first_and_last_frame(self):
        self.assertEqual(mosaic.view_indices(10, 4, loop=False), [0, 3, 6, 9])

    def test_single_frame_clip(self):
        self.assertEqual(mosaic.view_indices(1, 4, loop=False), [0, 0, 0, 0])

    def test_end_views_are_exact_and_middle_views_are_searched(self):
        def quality(i):
            return (1.0 if i == 4 else 0.0), True
        chosen = mosaic.select_views(10, 4, 2, quality, loop=False)
        self.assertEqual(chosen[0], 0)
        self.assertEqual(chosen[-1], 9)
        self.assertEqual(chosen[1], 4)

    def test_middle_view_never_takes_the_last_frame(self):
        def quality(i):
            return (1.0 if i == 9 else 0.0), True  # the sharpest frame is the end frame
        chosen = mosaic.select_views(10, 4, 3, quality, loop=False)
        self.assertEqual(chosen[-1], 9)
        self.assertLess(chosen[2], 9)
        self.assertEqual(chosen, sorted(set(chosen)))

    def test_angles_for_a_270_degree_turn(self):
        indices = mosaic.view_indices(10, 4, loop=False)
        angles = mosaic.view_angles(indices, 10, 270, loop=False)
        self.assertEqual([round(a) for a in angles], [0, 90, 180, 270])

    def test_angles_for_a_full_loop(self):
        indices = mosaic.view_indices(8, 4, loop=True)
        angles = mosaic.view_angles(indices, 8, 360, loop=True)
        self.assertEqual([round(a) for a in angles], [0, 90, 180, 270])

    def test_degrees_per_frame(self):
        self.assertAlmostEqual(mosaic.degrees_per_frame(10, 270, loop=False), 30.0)
        self.assertAlmostEqual(mosaic.degrees_per_frame(8, 360, loop=True), 45.0)


class TileAndComposeTests(unittest.TestCase):
    def test_tile_size_keeps_aspect_and_does_not_upscale(self):
        self.assertEqual(mosaic.tile_size(1080, 1920, 512), (288, 512))
        self.assertEqual(mosaic.tile_size(480, 640, 1024), (480, 640))  # smaller source: no upscale

    def test_compose_reading_order(self):
        rows, cols, th, tw = 2, 3, 2, 2
        # tile k is filled with the value k, so the sheet shows where each view landed
        tiles = np.stack([np.full((th, tw, 1), k, dtype=np.float32) for k in range(rows * cols)])
        sheet = mosaic.compose(tiles, rows, cols)
        self.assertEqual(sheet.shape, (rows * th, cols * tw, 1))
        self.assertEqual(sheet[0, 0, 0], 0)   # top left
        self.assertEqual(sheet[0, 2, 0], 1)   # top, second column
        self.assertEqual(sheet[0, 4, 0], 2)   # top right
        self.assertEqual(sheet[2, 0, 0], 3)   # bottom left
        self.assertEqual(sheet[3, 5, 0], 5)   # bottom right

    def test_compose_rejects_wrong_count(self):
        tiles = np.zeros((5, 2, 2, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            mosaic.compose(tiles, 2, 3)


class ReferenceLimitTests(unittest.TestCase):
    def test_16_9_sheet_is_valid(self):
        self.assertEqual(mosaic.reference_issues(864, 1536), [])

    def test_too_wide_sheet_is_reported(self):
        # 2x3 grid of 16:9 views is 48 x 18 units: ratio 2.67, above the 2.5 limit
        issues = mosaic.reference_issues(18 * 100, 48 * 100)
        self.assertEqual(len(issues), 1)
        self.assertIn("ratio", issues[0])

    def test_too_small_sheet_is_reported(self):
        self.assertTrue(mosaic.reference_issues(128, 200))


class DescribeTests(unittest.TestCase):
    def test_describes_the_grid(self):
        text = mosaic.describe(3, 3)
        self.assertIn("3x3 grid of 9 views", text)


@unittest.skipIf(torch is None, "torch is not installed")
class NodeTests(unittest.TestCase):
    def _clip(self, frames, h=64, w=112):
        # frame k is filled with the value k / frames, so each view can be traced back to its frame
        clip = torch.zeros(frames, h, w, 3)
        for k in range(frames):
            clip[k] = k / frames
        return clip

    def test_output_shape_and_frame_choice(self):
        node = nodes.MiniMaxH3VideoMosaic()
        clip = self._clip(24)
        image, description = node.run(clip, "2x2", 32, sharpness_window=0, loop=True)["result"]
        self.assertEqual(tuple(image.shape), (1, 2 * 18, 2 * 32, 3))
        self.assertIn("2x2 grid of 4 views", description)

        # views in reading order come from frames 0, 6, 12, 18
        expected = [0, 6, 12, 18]
        for pos, frame in enumerate(expected):
            r, c = divmod(pos, 2)
            tile = image[0, r * 18:(r + 1) * 18, c * 32:(c + 1) * 32]
            self.assertAlmostEqual(float(tile.mean()), frame / 24, places=2)

    def test_sharpest_frame_is_picked_by_the_node(self):
        clip = torch.full((24, 64, 112, 3), 0.5)
        yy, xx = torch.meshgrid(torch.arange(64), torch.arange(112), indexing="ij")
        clip[2] = ((yy + xx) % 2).float().unsqueeze(-1).expand(64, 112, 3)  # sharp checkerboard, all else flat
        node = nodes.MiniMaxH3VideoMosaic()
        report = node.run(clip, "2x2", 32, sharpness_window=2, loop=True)["ui"]["text"][0]
        # targets 0, 6, 12, 18: frame 2 wins the window of view 0, the others are flat and keep the first frame
        self.assertIn("Frames used: 2, 4, 10, 16", report)

    def test_window_zero_reports_exact_frames(self):
        node = nodes.MiniMaxH3VideoMosaic()
        report = node.run(self._clip(24), "2x2", 32, sharpness_window=0, loop=True)["ui"]["text"][0]
        self.assertIn("Frames used: 0, 6, 12, 18", report)

    def test_start_to_end_is_the_default(self):
        node = nodes.MiniMaxH3VideoMosaic()
        report = node.run(self._clip(10), "2x2", 32, sharpness_window=0)["ui"]["text"][0]
        self.assertIn("Frames used: 0, 3, 6, 9", report)
        self.assertIn("Approximate view angles: 0, 90, 180, 270 degrees", report)

    def test_start_to_end_keeps_first_and_last_frame_with_window(self):
        node = nodes.MiniMaxH3VideoMosaic()
        clip = torch.full((10, 64, 112, 3), 0.5)
        yy, xx = torch.meshgrid(torch.arange(64), torch.arange(112), indexing="ij")
        clip[4] = ((yy + xx) % 2).float().unsqueeze(-1).expand(64, 112, 3)  # sharp frame inside the window of view 1
        report = node.run(clip, "2x2", 32, sharpness_window=2)["ui"]["text"][0]
        frames = report.split("Frames used: ")[1].split("\n")[0].split(", ")
        self.assertEqual(frames[0], "0")
        self.assertEqual(frames[-1], "9")
        self.assertEqual(frames[1], "4")

    def test_default_grid_is_2x2(self):
        inputs = nodes.MiniMaxH3VideoMosaic.INPUT_TYPES()
        self.assertEqual(inputs["required"]["grid"][1]["default"], "2x2")
        self.assertIn("2x2", inputs["required"]["grid"][0])

    def test_no_prompt_input(self):
        inputs = nodes.MiniMaxH3VideoMosaic.INPUT_TYPES()
        self.assertNotIn("prompt", inputs.get("required", {}))
        self.assertNotIn("prompt", inputs.get("optional", {}))

    def test_single_frame_warns(self):
        node = nodes.MiniMaxH3VideoMosaic()
        result = node.run(self._clip(1), "2x2", 32)
        self.assertIn("single frame", result["ui"]["text"][0])


if __name__ == "__main__":
    unittest.main()
