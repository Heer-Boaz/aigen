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
    parse_picks, parse_placements, room_for, scale_frame, trim_frame, turned_part,
)
from aigen.progress import SILENT_STATUS
from aigen.workflow_batch import directory_names
from aigen.workflow_commands import add_workflow_commands, run_workflow_command
from aigen.workflow_document_io import load_workflow_document
from aigen.workflow_execution import WorkflowExecutionError
from aigen.workflow_graph import NodeKind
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

    def test_frame_tables_name_the_line_that_is_wrong(self):
        self.assertEqual(parse_offsets("2 -3 4\n\n5 0 1"), {2: (-3, 4), 5: (0, 1)})
        self.assertEqual(parse_placements("1 1.5 20 -30 behind mirror")[1], PartPlacement(1.5, 20, -30, True, True))
        self.assertEqual(parse_placements("1 1 2 over 3 4 5 over 6 7 8 9")[1].over, ((3, 4, 5), (6, 7, 8, 9)))
        self.assertEqual(parse_picks("1-3 2, 3-2"), (1, 2, 3, 2, 3, 2))
        self.assertEqual(parse_holds("3", 2), (3, 3))
        for parse, text, message in (
            (parse_offsets, "1 2", "Frame 1 needs"), (parse_offsets, "1 0 0\n1 1 1", "listed twice"),
            (parse_offsets, "4 0 0", "there are 3 frames"), (parse_placements, "2 1", "Frame 2 needs"),
            (parse_placements, "2 1 2 3 4", "Frame 2 needs"), (parse_placements, "x 1 2", "frame number"),
            (parse_holds, "1, 2", "2 holds for 3 frames"), (parse_holds, "1 0 2", "positive"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                parse(text, 3)
        self.assertEqual(room_for((4, 4), Image.new("RGBA", (4, 4), "red"), 1, -2), (1, 2))

    def test_trimming_keeps_the_pivot_in_the_middle(self):
        frame = Image.new("RGBA", (20, 10))
        frame.paste("red", (9, 3, 14, 8))
        self.assertEqual(trim_frame(frame, "bottom").size, (8, 7))
        self.assertEqual(trim_frame(frame, "bottom").getpixel((3, 0))[3], 255)
        self.assertEqual(trim_frame(frame, "center").size, (8, 6))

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
                     filename=sheet + "_{number}@pivot=bottom")
        timed = flow.add("time-frames", "time", images=Step("walk-indexed", NodeKind.APPLY_PALETTE), holds="3 5", repeat=2)
        flow.add("pick-frames", "picked", images=timed, frames="3-2 1")

        def run():
            return flow.run(runs_root=root / "runs")

        result = run()
        files = sorted((root / "game").iterdir())
        self.assertEqual([path.name for path in files], [
            f"{sheet}_{number}@pivot=bottom.png" for sheet in ("jump", "walk") for number in (1, 2)])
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

    def test_every_node_can_be_described(self):
        self.assertEqual(len(describe_nodes(()).splitlines()), len(NodeKind))
        self.assertIn("mode = 'grid'  (grid, components, auto)", describe_nodes(tuple(NodeKind)))


if __name__ == "__main__":
    unittest.main()
