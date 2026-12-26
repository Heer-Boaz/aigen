from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from aigen.animation_frames import fit_frames
from aigen.frame_reports import compare_frames, inspect_frames
from aigen.sprite_sheets import pack_sprite_sheet, split_sprite_sheet
from aigen.workflow_graph import (
    CompareFramesConfig, FitFramesConfig, InspectFramesConfig, PackSpriteSheetConfig, SplitSpriteSheetConfig,
)


class AnimationFrameTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def save(self, *frames: Image.Image) -> list[Path]:
        paths = []
        for i, frame in enumerate(frames):
            path = self.root / f"{i}.png"
            frame.save(path)
            paths.append(path)
        return paths

    def test_irregular_grid_preserves_remainders_and_row_major_order(self):
        sheet = Image.new("RGBA", (7, 5))
        for i, xy in enumerate(((0, 0), (2, 0), (6, 1), (1, 4), (3, 4), (6, 4)), 1):
            sheet.putpixel(xy, (10, 20, 30, i))
        frames = list(split_sprite_sheet(sheet, SplitSpriteSheetConfig(columns=3, rows=2)))
        self.assertEqual({frame.size for frame in frames}, {(3, 3)})
        self.assertEqual([frame.getchannel("A").getextrema()[1] for frame in frames], list(range(1, 7)))
        with self.assertRaisesRegex(ValueError, "Cannot fit"):
            list(split_sprite_sheet(sheet, SplitSpriteSheetConfig(columns=4, rows=2, spacing=2)))
        with self.assertRaisesRegex(ValueError, "count exceeds"):
            SplitSpriteSheetConfig(columns=2, rows=1, count=3)

    def test_roundtrip_keeps_partial_alpha_hidden_rgb_and_unused_cell(self):
        originals = [Image.new("RGBA", (3, 2), (159, 60, 33, a)) for a in (0, 121, 255)]
        grid = dict(columns=2, margin=2, spacing=3)
        sheet = pack_sprite_sheet(self.save(*originals), PackSpriteSheetConfig(**grid))
        self.assertEqual(sheet.size, (13, 11))
        self.assertEqual(sheet.getpixel((0, 0)), (0, 0, 0, 0))
        self.assertEqual(sheet.getpixel((5, 2)), (0, 0, 0, 0))
        self.assertEqual(sheet.getpixel((8, 7)), (0, 0, 0, 0))
        frames = list(split_sprite_sheet(sheet, SplitSpriteSheetConfig(**grid, rows=2, count=3)))
        self.assertEqual([f.tobytes() for f in frames], [f.tobytes() for f in originals])
        with self.assertRaisesRegex(ValueError, "Fit frames"):
            pack_sprite_sheet(self.save(originals[0], Image.new("RGB", (4, 2))), PackSpriteSheetConfig())

    def test_components_keep_overhangs_without_borrowing_a_neighbor_or_noise(self):
        sheet = Image.new("RGBA", (20, 10))
        sheet.paste((50, 0, 0, 200), (2, 1, 12, 4))
        sheet.paste("blue", (8, 6, 17, 9))
        sheet.putpixel((17, 9), (200, 200, 0, 255))  # diagonal contact
        sheet.putpixel((0, 0), (255, 0, 0, 255))
        sheet.putpixel((2, 4), (255, 0, 0, 50))
        config = SplitSpriteSheetConfig(columns=2, rows=1, mode="components", min_area=2)
        first, second = split_sprite_sheet(sheet, config)
        self.assertEqual(first.size, second.size)
        self.assertEqual(first.size, (14, 10))
        self.assertEqual(first.getbbox(), (4, 1, 14, 4))
        self.assertEqual(first.getpixel((13, 3)), (50, 0, 0, 200))
        self.assertEqual(second.getbbox(), (0, 6, 10, 10))
        self.assertEqual(second.getpixel((0, 6)), (0, 0, 255, 255))
        self.assertEqual(first.getpixel((12, 6)), (0, 0, 0, 0))
        with self.assertRaisesRegex(ValueError, "No component in frame"):
            list(split_sprite_sheet(Image.new("RGB", (20, 10), "white"), config))

    def test_shared_scale_bottom_band_and_intentional_empty_frame(self):
        a = Image.new("RGBA", (18, 12))
        a.paste("red", (0, 1, 12, 4))
        a.paste("red", (8, 4, 12, 11))
        b = Image.new("RGBA", (12, 12))
        b.paste("blue", (2, 1, 6, 6))
        paths = self.save(a, b, Image.new("RGBA", (8, 8)))
        original = FitFramesConfig(width=0, height=0, anchor="base", base_rows=2)
        long, short, empty = fit_frames(paths, original)
        self.assertEqual(long.size, (20, 10))
        self.assertEqual(long.getbbox(), (0, 0, 12, 10))
        self.assertEqual(short.getbbox(), (8, 5, 12, 10))
        self.assertIsNone(empty.getbbox())
        scaled = FitFramesConfig(width=0, height=24, padding=2, anchor="base", base_rows=2)
        long, short, empty = fit_frames(paths, scaled)
        self.assertEqual(short.size, (44, 24))
        self.assertEqual(long.getbbox(), (2, 2, 26, 22))
        self.assertEqual(short.getbbox(), (18, 12, 26, 22))
        self.assertEqual(empty.size, short.size)
        with self.assertRaisesRegex(ValueError, "No visible frames"):
            list(fit_frames(paths[-1:], original))
        with self.assertRaisesRegex(ValueError, "Padding"):
            FitFramesConfig(width=5, height=2, padding=1)

    def test_canvas_motion_and_center_alignment_use_distinct_coordinate_systems(self):
        a = Image.new("RGBA", (10, 8))
        b = a.copy()
        a.paste("red", (1, 1, 3, 7))
        b.paste("blue", (6, 0, 8, 4))
        paths = self.save(a, b)
        for anchor, expected in (
            ("canvas", [(1, 1, 3, 7), (6, 0, 8, 4)]),
            ("center", [(0, 0, 2, 6), (0, 1, 2, 5)]),
            ("bottom", [(0, 0, 2, 6), (0, 2, 2, 6)]),
        ):
            with self.subTest(anchor=anchor):
                result = fit_frames(paths, FitFramesConfig(width=0, height=0, anchor=anchor))
                self.assertEqual([frame.getbbox() for frame in result], expected)

    def test_indexed_alpha_and_premultiplication_before_hard_alpha(self):
        source = Image.new("P", (2, 1))
        source.putpalette([255, 0, 0, 0, 0, 255])
        source.putpixel((1, 0), 1)
        source.info["transparency"] = 0
        paths = self.save(source)
        for cutoff, expected in ((0, 128), (128, 255), (129, 0)):
            config = FitFramesConfig(width=1, height=1, resample="box", hard_alpha=cutoff)
            frame, = fit_frames(paths, config)
            self.assertEqual(frame.getpixel((0, 0)), (0, 0, 255, expected))

    def test_inspection_reports_thresholded_extents_without_dropping_empty_slots(self):
        frame = Image.new("RGBA", (10, 9))
        frame.paste("gold", (6, 3, 10, 7))
        frame.paste((10, 10, 10, 50), (0, 2, 4, 3))
        frame.putpixel((0, 8), (20, 30, 40, 255))
        paths = self.save(frame, Image.new("RGBA", (10, 9)))
        _, report = inspect_frames(paths, InspectFramesConfig(min_area=2))
        seen, blank = report["frames"]
        self.assertEqual(seen["bounds"], (6, 3, 10, 7))
        self.assertEqual(seen["base"], (6, 10))
        self.assertEqual(seen["edges"], ["right"])
        self.assertEqual(seen["visible_pixels"], 16)
        self.assertEqual(seen["ignored_regions"], 1)
        self.assertEqual(seen["partial_alpha_pixels"], 4)
        self.assertIsNone(blank["bounds"])
        self.assertEqual(report["empty"], 1)

    def test_comparison_order_static_reference_and_filtered_premultiplied_error(self):
        a = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
        b = Image.new("RGBA", (4, 4), (0, 255, 0, 0))
        c = b.copy()
        c.putpixel((0, 0), (0, 255, 0, 128))
        paths = self.save(a, b, c)
        for pairing, view, expected in (
            ("loop", "difference", [(1, 2), (2, 3), (3, 1)]),
            ("first", "overlay", [(1, 2), (1, 3)]),
            ("previous", "side-by-side", [(1, 2), (2, 3)]),
        ):
            _, report = compare_frames(paths, None, CompareFramesConfig(pairing=pairing, view=view))
            pairs = report["pairs"]
            self.assertEqual([(p["from"], p["to"]) for p in pairs], expected)
            self.assertEqual(pairs[0]["changed_pixels"], 0)
            self.assertEqual(pairs[1]["changed_pixels"], 1)
            self.assertEqual(pairs[1]["mean_absolute_error"], 4)
        _, report = compare_frames(paths, paths[:1], CompareFramesConfig(tolerance=128))
        self.assertEqual(report["unchanged"], 3)
        self.assertEqual(report["pairs"][-1]["max_error"], 128)
        with self.assertRaisesRegex(ValueError, "matching frames"):
            compare_frames(paths, paths[:2], CompareFramesConfig())
        with self.assertRaisesRegex(ValueError, "reference"):
            compare_frames(paths[:1], None, CompareFramesConfig())
        Image.new("RGB", (6, 5)).save(paths[1])
        with self.assertRaisesRegex(ValueError, "sizes differ"):
            compare_frames(paths, None, CompareFramesConfig())
