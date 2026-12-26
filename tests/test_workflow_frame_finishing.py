import argparse
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from aigen.frame_finishing import (
    PartPlacement, apply_palette, make_palette, overlay_part, palette_colors, parse_holds, parse_offsets,
    parse_picks, parse_placements, parse_turns, room_for, scale_frame, trim_frame, trim_reach, turn_frame, turn_reach,
    turned_part,
)
from aigen.progress import SILENT_STATUS
from aigen.sprite_sheets import split_sprite_sheet
from aigen.workflow_batch import directory_names
from aigen.workflow_commands import add_workflow_commands, run_workflow_command
from aigen.workflow_document_io import load_workflow_document
from aigen.workflow_execution import WorkflowExecutionError
from aigen.workflow_graph import NodeKind, SplitSpriteSheetConfig
from aigen.workflow_node_help import describe_nodes
from aigen.workflow_results import load_node_result
from aigen.workflow_script import Flow, Step


class FrameFinishingTests(unittest.TestCase):
    def test_scaling_ignores_hidden_colors_and_leaves_a_hard_edge(self):
        image = Image.new("RGBA", (4, 2), (255, 0, 255, 0))
        image.paste((40, 80, 120, 255), (0, 0, 1, 2))
        image.paste((40, 80, 120, 255), (2, 0, 4, 1))
        image.paste((0, 160, 0, 200), (2, 1, 4, 2))
        small = scale_frame(image, 0.5, 0, 129)
        self.assertEqual(small.size, (2, 1))
        self.assertEqual(small.getpixel((0, 0))[3], 0)
        self.assertEqual(scale_frame(image, 0.5, 0, 128).getpixel((0, 0)), (40, 80, 120, 255))
        self.assertEqual(small.getpixel((1, 0))[3], 255)
        opaque = Image.new("RGBA", (2, 1), (10, 20, 30, 255))
        opaque.putpixel((1, 0), (200, 0, 0, 255))
        self.assertEqual(scale_frame(opaque, 3, 0, 128).tobytes(),
                         opaque.resize((6, 3), Image.Resampling.NEAREST).tobytes())

    def test_the_pivot_stays_between_the_same_pixels_at_every_width(self):
        for width in (40, 41, 46, 53):
            image = Image.new("RGBA", (width, 20))
            image.paste((40, 80, 120, 255), (width // 2 - 9, 11, width // 2 + 9, 20))
            small = scale_frame(image, 1 / 3, 0, 128, pivot="bottom")
            middle = small.width // 2
            self.assertEqual(small.getbbox(), (middle - 3, small.height - 3, middle + 3, small.height))
        for size in ((40, 21), (41, 30), (53, 44)):
            image, (x, y) = Image.new("RGBA", size), (size[0] // 2, size[1] // 2)
            image.paste((40, 80, 120, 255), (x - 9, y - 6, x + 9, y + 6))
            small = scale_frame(image, 1 / 3, 0, 128, pivot="center")
            x, y = small.width // 2, small.height // 2
            self.assertEqual(small.getbbox(), (x - 3, y - 2, x + 3, y + 2))

    def test_a_drawing_turns_around_its_middle(self):
        arrow = Image.new("RGBA", (41, 20))
        arrow.paste("red", (12, 8, 32, 12))
        reach = turn_reach(arrow)
        turned = {angle: turn_frame(arrow, angle, reach).getbbox() for angle in (0, 90, 180)}
        self.assertEqual(turned, {0: (reach - 8, reach - 2, reach + 12, reach + 2),
                                  90: (reach - 2, reach - 12, reach + 2, reach + 8),
                                  180: (reach - 12, reach - 2, reach + 8, reach + 2)})

    def test_a_palette_serves_all_images_and_fits_the_machine(self):
        red, blue = (Image.new("RGBA", (4, 4), color) for color in ((201, 3, 9, 255), (4, 5, 250, 255)))
        blue.putpixel((0, 0), (9, 200, 9, 0))
        colors = palette_colors(make_palette([red, blue], 255, 5))
        self.assertEqual(sorted(colors), [(0, 8, 247), (198, 0, 8)])
        indexed = apply_palette(blue, colors)
        self.assertEqual(indexed.mode, "P")
        self.assertEqual(indexed.convert("RGBA").getpixel((0, 0))[3], 0)
        self.assertEqual(indexed.convert("RGBA").getpixel((1, 1)), (0, 8, 247, 255))
        # Black is not in the palette, so the nearest color that is there has to come out.
        self.assertIn(apply_palette(Image.new("RGBA", (1, 1), "black"), colors).convert("RGB").getpixel((0, 0)), colors)

    def test_parts_go_in_front_or_behind_from_the_middle_of_the_bottom_edge(self):
        frame = Image.new("RGBA", (20, 20))
        frame.paste("blue", (10, 0, 20, 20))
        part = Image.new("RGBA", (12, 12))
        part.paste("red", (2, 2, 10, 10))
        part.paste("lime", (2, 2, 4, 10))
        def put(place):
            return overlay_part(frame, turned_part(part, place, 0.5, 0), place)

        front = put(PartPlacement(0, 10, 0, False, False))
        self.assertEqual([front.getpixel((x, 9))[:3] for x in (8, 9, 10)], [(0, 255, 0), (255, 0, 0), (255, 0, 0)])
        self.assertEqual(front.getpixel((12, 9)), (0, 0, 255, 255))
        behind = put(PartPlacement(0, 10, 0, True, True))
        self.assertEqual([behind.getpixel((x, 9))[:3] for x in (8, 10, 11)], [(255, 0, 0), (0, 0, 255), (0, 0, 255)])
        held = put(PartPlacement(0, 10, 0, False, False, ((1, 10, 1.5), (-2, 12, 0, 11))))
        # The circle keeps the figure in front, and the box has no figure to keep.
        self.assertEqual([held.getpixel((x, 9))[:3] for x in (8, 10)], [(0, 255, 0), (0, 0, 255)])
        self.assertEqual(held.getpixel((9, 8))[:3], (255, 0, 0))

    def test_a_part_turns_around_its_grip_and_stays_on_it(self):
        # A sword of 40 pixels, held at 4 pixels from its end.
        sword = Image.new("RGBA", (60, 12))
        sword.paste("red", (10, 4, 50, 8))
        sword.paste("lime", (10, 4, 18, 8))
        for size in ((41, 40), (60, 40)):
            frame = Image.new("RGBA", size)
            held = {}
            for angle, mirror in ((0, False), (90, False), (180, False), (0, True)):
                place = PartPlacement(2.5, 20.5, angle, False, mirror, at=(14, 6))
                held[angle, mirror] = overlay_part(frame, turned_part(sword, place, 0.5, 0), place)
            middle = size[0] // 2 + 2
            self.assertEqual(held[0, False].getbbox(), (middle - 2, 19, middle + 18, 21))
            self.assertEqual(held[90, False].getbbox(), (middle - 1, 2, middle + 1, 22))
            self.assertEqual(held[180, False].getbbox(), (middle - 18, 19, middle + 2, 21))
            self.assertEqual(held[0, True].tobytes(), held[180, False].tobytes())

    def test_a_longer_reach_in_one_frame_leaves_the_others_as_they_are(self):
        small, reaching = Image.new("RGBA", (40, 20)), Image.new("RGBA", (40, 20))
        for sheet in (small, reaching):
            sheet.paste("red", (8, 6, 13, 17))
            sheet.paste("blue", (27, 5, 32, 17))
        reaching.paste("blue", (17, 8, 27, 10))
        first = {}
        for room in (0, 0.25):
            config = SplitSpriteSheetConfig(columns=2, rows=1, mode="components", room=room)
            first[room] = [next(split_sprite_sheet(sheet, config)) for sheet in (small, reaching)]
        self.assertEqual([frame.size for frame in first[0]], [(20, 20), (23, 20)])
        self.assertEqual([frame.size for frame in first[0.25]], [(30, 30), (30, 30)])
        self.assertEqual(first[0.25][0].tobytes(), first[0.25][1].tobytes())
        cells = split_sprite_sheet(small, SplitSpriteSheetConfig(columns=3, rows=2, cell_width=12, cell_height=9, count=1))
        self.assertEqual(next(cells).size, (12, 9))

    def test_areas_cut_boxes_and_outlines_from_a_drawing(self):
        drawing = Image.new("RGBA", (30, 20), (200, 0, 0, 255))
        drawing.paste((0, 0, 200, 90), (0, 0, 4, 20))
        box, outline = split_sprite_sheet(drawing, SplitSpriteSheetConfig(mode="areas", areas="2 1 12 9\n\n10 5 20 5 10 15"))
        self.assertEqual((box.size, box.getbbox()), ((10, 8), (2, 0, 10, 8)))
        self.assertEqual((outline.size, outline.getpixel((1, 1))[3], outline.getpixel((9, 9))[3]), ((11, 11), 255, 0))
        for areas, message in (("", "a line per frame"), ("1 2 3", "three or more points"), ("5 5 5 9", "left top"),
                               ("1 2 3 x", "whole numbers"), ("0 0 31 5", "sticks out")):
            with self.subTest(areas=areas), self.assertRaisesRegex(ValueError, message):
                list(split_sprite_sheet(drawing, SplitSpriteSheetConfig(mode="areas", areas=areas)))

    def test_frame_tables_name_the_line_that_is_wrong(self):
        self.assertEqual(parse_offsets("2 -3 4\n\n5 0 1"), {2: (-3, 4), 5: (0, 1)})
        self.assertEqual(parse_turns("1-2 45\n3 -9.5"), {1: 45, 2: 45, 3: -9.5})
        self.assertEqual(parse_placements("1 1.5 20 -30 behind mirror")[1], PartPlacement(1.5, 20, -30, True, True))
        self.assertEqual(parse_placements("1 1 2 over 3 4 5 over 6 7 8 9")[1].over, ((3, 4, 5), (6, 7, 8, 9)))
        self.assertEqual(parse_placements("1 1 2 at 3 4 over 5 6 7")[1], PartPlacement(1, 2, 0, False, False, ((5, 6, 7),), (3, 4)))
        self.assertEqual(parse_picks("1-3 2, 3-2"), (1, 2, 3, 2, 3, 2))
        self.assertEqual(parse_picks("1-12/4 9-1/4"), (1, 5, 9, 9, 5, 1))
        for wrong in ("1-4/0", "1-4/", "/2"):
            with self.assertRaisesRegex(ValueError, "Not a frame"):
                parse_picks(wrong)
        self.assertEqual(parse_holds("3", 2), (3, 3))
        for parse, text, message in (
            (parse_offsets, "1 2", "Frame 1 needs"), (parse_offsets, "1 0 0\n1 1 1", "listed twice"),
            (parse_offsets, "2-4 0 0", "there are 3 frames"), (parse_offsets, "3-1 0 0", "a range such as"), (parse_turns, "1 2 3", "one number"),
            (parse_offsets, "4 0 0", "there are 3 frames"), (parse_placements, "2 1", "Frame 2 needs"),
            (parse_placements, "2 1 2 3 4", "Frame 2 needs"),
            (parse_placements, "2 1 2 at 3", "Frame 2 needs"), (parse_placements, "2 1 2 at 3 4 at 5 6", "Frame 2 needs"), (parse_placements, "x 1 2", "frame number"),
            (parse_holds, "1, 2", "2 holds for 3 frames"), (parse_holds, "1 0 2", "positive"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                parse(text, 3)
        self.assertEqual(room_for((4, 4), Image.new("RGBA", (4, 4), "red"), 1, -2), (1, 2, 0))
        self.assertEqual(room_for((4, 4), Image.new("RGBA", (4, 4), "red"), 1, 2, "center"), (1, 2, 2))

    def test_trimming_keeps_the_pivot_in_the_middle(self):
        frame = Image.new("RGBA", (20, 10))
        frame.paste("red", (9, 3, 14, 8))
        for pivot, size, box in (("bottom", (8, 7), (3, 0, 8, 5)), ("center", (8, 6), (3, 1, 8, 6))):
            trimmed = trim_frame(frame, pivot, trim_reach(frame, pivot))
            self.assertEqual((trimmed.size, trimmed.getbbox()), (size, box))
        self.assertEqual(trim_frame(frame, "bottom", (6, 9)).getchannel("A").getbbox(), (5, 2, 10, 7))

    def test_directories_list_frames_in_numeric_order(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        for name in ("walk_10.png", "walk_2.png", "jump_1.png", "7.png"):
            (directory / name).touch()
        self.assertEqual(directory_names(directory, "*"), ("7.png", "jump_1.png", "walk_2.png", "walk_10.png"))

    def test_finishes_two_sequences_with_one_palette_and_writes_their_files(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        for sheet, colors in (("walk", ("red", "maroon")), ("jump", ("lime", "navy"))):
            (root / sheet).mkdir()
            for number, color in enumerate(colors, 1):
                frame = Image.new("RGBA", (16, 16))
                frame.paste(color, (4, 4, 12, 16))
                frame.save(root / sheet / f"{number}.png")
        Image.new("RGBA", (4, 4), "white").save(root / "hat.png")
        flow = Flow("Game")
        hat = flow.add("image-source", "hat", path=str(root / "hat.png"))
        parts = {}
        for sheet in ("walk", "jump"):
            files = flow.add("image-source", mode="directory", path=str(root / sheet))
            frames = flow.add("images-to-frames", f"{sheet}-frames", images=files)
            nudged = flow.add("nudge-frames", images=frames, offsets="2 0 -2")
            small = flow.add("scale-frames", f"{sheet}-small", images=nudged, factor=0.5, sharpen=0)
            parts[sheet] = flow.add("overlay-part", images=small, part=hat, placements="1 0 8", factor=0.5, sharpen=0)
        palette = flow.add("make-palette", "palette", images=list(parts.values()), bits=5)
        for sheet, frames in parts.items():
            indexed = flow.add("apply-palette", f"{sheet}-indexed", images=frames, palette=palette)
            flow.add("export-frames", f"{sheet}-export", images=indexed, path=str(root / "game"),
                     filename=sheet + "_{number}@pivot=bottom", first=1 if sheet == "walk" else 2)
        # One frame can be the picture that others look at, and both sheets get the same change.
        walk, jump = (Step(f"{sheet}-small", NodeKind.SCALE_FRAMES) for sheet in ("walk", "jump"))
        like = flow.add("pick-frames", "like", images=jump, frames="2")
        measured = flow.add("pick-frames", "measured", images=walk, frames="1")
        flow.add("trim-frames", "same-size", together=True, images=flow.add(
            "match-frame-colors", images=walk, reference=like, measured=measured, strength=1))
        timed = flow.add("time-frames", "time", images=Step("walk-indexed", NodeKind.APPLY_PALETTE), holds="3 5", repeat=2)
        flow.add("pick-frames", "picked", images=timed, frames="3-2 1")

        def run():
            return flow.run(runs_root=root / "runs")

        result = run()
        files = sorted((root / "game").iterdir())
        self.assertEqual([path.name for path in files], [
            f"{name}@pivot=bottom.png" for name in ("jump_2", "jump_3", "walk_1", "walk_2")])
        palettes = set()
        for path in files:
            with Image.open(path) as image:
                self.assertEqual((image.mode, image.size, image.info["transparency"]), ("P", (8, 9), 0))
                palettes.add(tuple(image.getpalette()))
        self.assertEqual(len(palettes), 1)
        first, second = (np.asarray(Image.open(files[index]).convert("RGBA")) for index in (2, 3))
        self.assertEqual(first[0, 4].tolist(), [255, 255, 255, 255])
        self.assertEqual(second[2, 4].tolist(), [132, 0, 0, 255])
        self.assertEqual((second[0, 4, 3], second[8, 4, 3]), (0, 0))
        timed = load_node_result(result.node_manifests["time"]).outputs["images"]
        self.assertEqual((timed.timeline.durations, timed.timeline.pts), ((3, 5, 3, 5), (0, 3, 8, 11)))
        self.assertEqual(load_node_result(result.node_manifests["palette"]).status, "completed")
        picked = result.terminal_outputs["picked"]["images"]
        self.assertEqual((picked.timeline.durations, picked.timeline.pts), ((3, 5, 3), (0, 3, 8)))
        self.assertEqual([path[-11:] for path in picked.paths], [f"frame-{number}.png" for number in (1, 2, 1)])
        colored = [Image.open(path) for path in result.terminal_outputs["same-size"]["images"].paths]
        self.assertEqual([(frame.size, frame.getpixel((0, 6))) for frame in colored], [
            ((4, 7), (0, 0, 128, 255)), ((4, 7), (0, 0, 128, 0))])
        with self.assertRaisesRegex(WorkflowExecutionError, "already exists"):
            run()

        # From here on by the command line, with the document that the script wrote.
        flow.save(root / "game.json")
        self.assertEqual(load_workflow_document(root / "game.json"), flow.document)

        def command(*arguments):
            parser = argparse.ArgumentParser()
            add_workflow_commands(parser.add_subparsers())
            output, errors = StringIO(), StringIO()
            code = run_workflow_command(parser.parse_args(["workflow", *map(str, arguments)]), output, errors,
                                        progress=SILENT_STATUS)
            return code, output.getvalue() + errors.getvalue()

        run_game = ("run", "--input", root / "game.json", "--runs-root", root / "runs")
        code, answer = command(*run_game, "--target", "walk-export", "--set", "walk-export.replace=true",
                               "--set", "walk-small.factor=1")
        self.assertEqual(code, 0, answer)
        with Image.open(files[2]) as image:
            self.assertEqual(image.size[0], 16)
        (root / "looks").mkdir()
        (root / "looks" / "1.png").write_text("earlier")
        code, answer = command(*run_game, "--save", f"walk-small={root / 'looks'}", "--save", f"time={root / 'time.png'}",
                               "--save", f"palette={root / 'palette.json'}", "--save", f"palette={root / 'palette.png'}")
        self.assertEqual(code, 0, answer)
        self.assertEqual(json.loads(answer)["saved"], [str(root / name) for name in ("looks", "time.png", "palette.json", "palette.png")])
        with Image.open(root / "looks" / "1.png") as image, Image.open(root / "time.png") as overview:
            self.assertEqual(image.size, (8, 8))
            self.assertEqual(overview.size, (2 * (8 * 8 + 4), 2 * (9 * 8 + 16)))
        for wrong, message in (("--save", "wlk=x"), "There is no node 'wlk'"), (("--set", "time.fsp=3"), "no fsp. It has: fps"), \
                (("--set", "time.fps=0"), "greater than 0"), (("--save", "time.image=x"), "has these outputs: images"):
            with self.subTest(wrong=wrong):
                code, answer = command(*run_game, *wrong)
                self.assertEqual(code, 1)
                self.assertIn(message, answer)

    def test_only_the_chosen_frames_get_the_colors_of_the_reference(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        colors = [(100, 60, 20, 255), (110, 60, 20, 255), (180, 140, 90, 255)]
        flow = Flow("Pale frames")
        pictures = []
        for number, color in enumerate(colors):
            Image.new("RGBA", (4, 4), color).save(root / f"{number}.png")
            pictures.append(flow.add("image-source", path=str(root / f"{number}.png")))
        frames = flow.add("images-to-frames", images=pictures)
        even = flow.add("match-frame-colors", images=frames, reference=pictures[0], strength=1, measure=0, frames="3")
        flow.run(runs_root=root / "runs", save={even: root / "even"})
        self.assertEqual([Image.open(root / "even" / f"{number}.png").getpixel((0, 0)) for number in (1, 2, 3)],
                         [colors[0], colors[1], colors[0]])

    def test_every_node_can_be_described(self):
        self.assertEqual(len(describe_nodes(()).splitlines()), len(NodeKind))
        self.assertIn("mode = 'grid'  (grid, components, auto, areas)", describe_nodes(tuple(NodeKind)))


if __name__ == "__main__":
    unittest.main()
