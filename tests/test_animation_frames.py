from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from aigen.animation_frames import fit_frames
from aigen.animation_reports import check_footing
from aigen.media_timing import FrameTimeline
from aigen.sprite_sheets import pack_sprite_sheet, split_sprite_sheet
from aigen.workflow_graph import CheckFootingConfig, FitFramesConfig, PackSpriteSheetConfig, SplitSpriteSheetConfig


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

    def test_padding_a_shorter_motion_preserves_its_scale_and_flight(self):
        frame = Image.new("RGBA", (6, 8))
        frame.paste("red", (1, 0, 5, 6))
        files = self.save(frame)
        settings = FitFramesConfig(width=12, height=12, anchor="canvas-bottom", resample="none")
        padded, = fit_frames(files, settings)
        self.assertEqual(padded.getbbox(), (4, 4, 8, 10))
        with self.assertRaisesRegex(ValueError, "Canvas too small"):
            list(fit_frames(files, settings.model_copy(update={"height": 7})))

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

    def test_bottom_pivot_preserves_air_below_a_jump(self):
        stand = Image.new("RGBA", (3, 8), "red")
        jump = Image.new("RGBA", (2, 5))
        jump.putpixel((1, 2), (40, 50, 60, 255))
        cells = fit_frames(self.save(stand, jump), FitFramesConfig(anchor="canvas-bottom", width=8, height=8))
        self.assertEqual([frame.getbbox() for frame in cells], [(3, 0, 6, 8), (4, 5, 5, 6)])
