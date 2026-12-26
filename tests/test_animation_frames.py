from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from aigen.animation_frames import fit_frames
from aigen.animation_reports import check_footing, compare_animations
from aigen.frame_reports import compare_frames, inspect_frames, inspect_sprite_sheet
from aigen.media_timing import FrameTimeline
from aigen.sprite_sheets import pack_sprite_sheet, split_sprite_sheet
from aigen.workflow_graph import (
    CheckFootingConfig, CompareAnimationsConfig, CompareFramesConfig, FitFramesConfig, InspectFramesConfig, InspectSpriteSheetConfig,
    PackSpriteSheetConfig, SplitSpriteSheetConfig,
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

    def test_auto_and_inspection_share_row_order_margin_and_filtering(self):
        sheet = Image.new("RGBA", (30, 20))
        sheet.paste("red", (1, 3, 5, 9))
        sheet.paste("green", (21, 1, 28, 8))
        sheet.paste((50, 0, 0, 220), (9, 12, 14, 17))
        sheet.paste("blue", (0, 0, 30, 1))
        sheet.putpixel((5, 11), (0, 255, 0, 255))
        settings = dict(min_area=2, margin=1)
        _, report = inspect_sprite_sheet(sheet, InspectSpriteSheetConfig(**settings))
        self.assertEqual(report["row_counts"], [2, 1])
        self.assertEqual((report["ignored_regions"], report["edge_contacts"]), (1, 2))
        self.assertEqual([r["bounds"] for r in report["regions"]],
                         [(1, 3, 5, 9), (21, 1, 28, 8), (9, 12, 14, 17)])
        config = SplitSpriteSheetConfig(mode="auto", columns=1, rows=1, count=3, **settings)
        frames = list(split_sprite_sheet(sheet, config))
        self.assertEqual(len(frames), 3)
        for frame, region in zip(frames, report["regions"], strict=True):
            self.assertEqual(frame.size, (7, 7))
            self.assertEqual(frame.crop(frame.getbbox()).tobytes(), sheet.crop(region["bounds"]).tobytes())
        with self.assertRaisesRegex(ValueError, "Expected 4 frames, found 3"):
            list(split_sprite_sheet(sheet, config.model_copy(update={"count": 4})))

    def test_auto_requires_visible_separated_regions_and_preserves_overlapping_bounds(self):
        config = SplitSpriteSheetConfig(mode="auto")
        for mode, message in (("RGB", "transparent gaps"), ("RGBA", "No visible regions")):
            with self.assertRaisesRegex(ValueError, message):
                list(split_sprite_sheet(Image.new(mode, (10, 10)), config))
        sheet = Image.new("RGBA", (14, 12))
        sheet.paste("red", (1, 1, 10, 3))
        sheet.paste("red", (1, 3, 3, 10))
        sheet.paste("blue", (5, 5, 13, 9))
        first, second = split_sprite_sheet(sheet, config)
        self.assertEqual(first.getpixel((6, 6)), (0, 0, 0, 0))
        self.assertEqual(second.getpixel((4, 4)), (0, 0, 255, 255))

    def test_centroid_keeps_mass_aligned_with_unequal_extents(self):
        left = Image.new("RGBA", (16, 10))
        left.paste("red", (1, 2, 5, 8))
        left.paste("blue", (5, 5, 12, 6))
        right = left.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        paths = self.save(left, right, Image.new("RGBA", (8, 8)))
        config = FitFramesConfig(width=0, height=0, anchor="centroid")
        output = list(fit_frames(paths, config))
        _, report = inspect_frames(self.save(*output), InspectFramesConfig())
        centers = [item["centroid"] for item in report["frames"]]
        self.assertEqual(centers[0], centers[1])
        self.assertIsNone(centers[2])
        self.assertNotEqual(report["frames"][0]["bounds"], report["frames"][1]["bounds"])

    def test_baseline_drift_skips_empty_frames(self):
        one = Image.new("RGBA", (15, 11))
        two = one.copy()
        one.paste("red", (1, 1, 4, 5))
        two.paste("green", (5, 2, 9, 9))
        paths = self.save(Image.new("RGBA", one.size), one, two)
        _, report = inspect_frames(paths, InspectFramesConfig())
        self.assertEqual(report["base_travel"], (4.5, 4))
        self.assertEqual([i["base_offset"] for i in report["frames"]], [None, (0, 0), (4.5, 4)])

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

    def test_floor_keeps_sideways_motion_or_balance_while_figures_stand(self):
        frames = [Image.new("RGBA", (20, 20)) for _ in range(2)]
        frames[0].paste("red", (2, 4, 6, 10))
        frames[1].paste("red", (12, 8, 16, 17))
        frames[1].paste("red", (16, 16, 20, 17))
        paths = self.save(*frames)
        for anchor, floor, size, boxes in (
            ("canvas", "each", (20, 17), [(2, 11, 6, 17), (12, 8, 20, 17)]),
            ("centroid", "each", (11, 9), [(3, 3, 7, 9), (3, 0, 11, 9)]),
            ("canvas", "all", (20, 17), [(2, 4, 6, 10), (12, 8, 20, 17)]),
        ):
            with self.subTest(anchor=anchor, floor=floor):
                result = list(fit_frames(paths, FitFramesConfig(width=0, height=0, anchor=anchor, floor=floor)))
                self.assertEqual([frame.size for frame in result], [size] * 2)
                self.assertEqual([frame.getbbox() for frame in result], boxes)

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

    def test_top_keeps_a_head_in_place_while_the_feet_pass(self):
        frames = []
        for foot in (0, 12, 24):
            frame = Image.new("RGBA", (40, 40))
            frame.paste("red", (12 + foot // 4, 4, 20 + foot // 4, 12))
            frame.paste("blue", (4 + foot, 12, 8 + foot, 30))
            frames.append(frame)
        result = list(fit_frames(self.save(*frames), FitFramesConfig(width=0, height=0, anchor="top", floor="each", base_rows=8)))
        heads = [frame.crop((0, 0, frame.width, 8)).getbbox() for frame in result]
        self.assertEqual(len(set(heads)), 1)
        middle = result[0].width // 2
        self.assertEqual((heads[0][0] - middle, heads[0][2] - middle), (-4, 4))
        self.assertEqual({frame.height for frame in result}, {26})

    def test_footing_finds_the_ticks_that_keep_the_standing_foot_in_place(self):
        frames = []
        for step in range(4):
            frame = Image.new("RGBA", (80, 60))
            # One foot stands and goes back 6 pixels a frame, the other swings ahead above the floor.
            frame.paste("red", (44 - 6 * step, 50, 54 - 6 * step, 60))
            frame.paste("white", (50 - 6 * step, 54, 54 - 6 * step, 60))
            frame.paste("red", (20 + 9 * step, 40, 30 + 9 * step, 50))
            frames.append(frame)
        paths = self.save(*frames)
        timeline = FrameTimeline(time_base=Fraction(1, 60), pts=(0, 3, 6, 8), durations=(3, 3, 2, 5))
        _, report = check_footing(paths, timeline, CheckFootingConfig(speed=3))
        # From the last frame to the first the other foot takes over, and this one is gone.
        self.assertEqual([frame["slide"] for frame in report["frames"]], [3, 3, 0, None])
        self.assertEqual((report["holds_that_fit"], report["slide"]), ([2, 2, 2, 5], 6))
        # 18 pixels in the 8 ticks that it stands.
        self.assertEqual(report["speed_that_fits"], 2.25)
        self.assertEqual(report["frames"][0]["foot"], (4, 14))
        _, backwards = check_footing(paths, timeline, CheckFootingConfig(speed=-3))
        self.assertEqual({frame["slide"] for frame in backwards["frames"][:3]}, {None})

    def test_animations_are_compared_with_the_colors_of_the_first(self):
        paths = self.save(*(Image.new("RGBA", size, color) for size, color in (
            ((8, 9), "red"), ((6, 12), "red"), ((8, 8), (225, 0, 0)), ((8, 8), "blue"))))
        config = CompareAnimationsConfig(names="idle\nkick 3\nspark", colors=4, width=40)
        image, report = compare_animations([paths[:2], paths[2:3], paths[3:]], config)
        idle, kick, spark = report["animations"]
        self.assertEqual((idle["size"], idle["color_difference"]), ((8, 12), 0))
        self.assertEqual((kick["color_difference"], spark["color_difference"]), (11.3, 176.3))
        self.assertGreaterEqual(image.width, 40)
        with self.assertRaisesRegex(ValueError, "3 names for 1"):
            compare_animations([paths[:1]], config)
