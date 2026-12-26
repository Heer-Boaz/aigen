from argparse import ArgumentParser
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from aigen.progress import SILENT_STATUS
from aigen.sprite_set import sprite_set_flow
from aigen.workflow_commands import add_workflow_commands, run_workflow_command
from aigen.workflow_document_io import load_workflow_document


FIGURE = """
output = "game"
filename = "hero_{animation}_{number}@{pivot}"
size = 0.5
bits = 5
max_width = 40

[reference]
image = "walk.png"
area = "0 0 40 40"
strength = 1

[parts.hat]
image = "hat.png"
scale = 0.5
origin = [4, 4]

[animations.walk]
sheet = "walk.png"
columns = 2
scale = 0.5
offsets = '''
2 4 0
'''
parts.hat = '''
1 0 12
2 0 12 behind
'''

[animations.hit]
sheet = "hit.png"
columns = 3
scale = 1
frames = "2-3"
first = 5
like = "walk"
parts.hat = "6 0 12 at 0 0"

[animations.spark]
sheet = "hit.png"
areas = "0 0 24 24"
scale = 0.5
frames = "1 1"
turns = "2 90"
anchor = "middle"
offsets = "1-2 3 1"

[animations.jump]
sheet = "flat.png"
background = "flat"
auto = true
min_area = 9
frames = "3 2"
scale = 1
anchor = "head"

[variants.bare_walk]
of = "walk"
frames = "2"
without = ["hat"]
"""


class SpriteSetTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        # The same figure of 8 by 8 pixels in the game, drawn twice as large on one sheet and in another color.
        for name, cells, cell, size, color in (("walk", 2, 40, 32, "red"), ("hit", 3, 24, 16, "blue")):
            sheet = Image.new("RGBA", (cells * cell, cell))
            for index in range(cells):
                # Each cell has it somewhere else.
                sheet.paste(color, (index * cell + index + 1, 5, index * cell + index + 1 + size, 5 + size))
            sheet.save(self.root / f"{name}.png")
        Image.new("RGBA", (8, 8), "lime").save(self.root / "hat.png")
        # Loose poses and a speck, on white. Only the last one is red.
        flat = Image.new("RGB", (90, 50), "white")
        for color, box in (("blue", (2, 3, 12, 13)), ("green", (30, 6, 46, 22)), ("red", (9, 30, 25, 46)), ("black", (80, 3, 81, 4))):
            flat.paste(color, box)
        flat.save(self.root / "flat.png")
        self.path = self.root / "hero.toml"
        self.path.write_text(FIGURE)

    def run_workflow(self, *arguments):
        parser = ArgumentParser()
        add_workflow_commands(parser.add_subparsers())
        errors = StringIO()
        code = run_workflow_command(parser.parse_args(["workflow", *map(str, arguments)]), StringIO(), errors,
                                    progress=SILENT_STATUS)
        return code, errors.getvalue()

    def picture(self, name):
        with Image.open(self.root / "game" / f"{name}.png") as image:
            self.assertEqual(image.mode, "P")
            return image.convert("RGBA")

    def test_a_figure_from_several_sheets(self):
        code, errors = self.run_workflow("run", "--input", self.path, "--runs-root", self.root / "runs")
        self.assertEqual(code, 0, errors)
        self.assertEqual(sorted(path.name for path in (self.root / "game").iterdir()), [
            f"hero_{name}.png" for name in (
                "bare_walk_1@bottom", "hit_5@bottom", "hit_6@bottom", "jump_1@bottom", "jump_2@bottom",
                "spark_1@center", "spark_2@center", "walk_1@bottom", "walk_2@bottom")])
        red, lime = (255, 0, 0, 255), (0, 255, 0, 255)
        walk, moved, bare = (self.picture(name) for name in ("hero_walk_1@bottom", "hero_walk_2@bottom", "hero_bare_walk_1@bottom"))
        # The hat of two game pixels is in the middle, six above the floor.
        self.assertEqual((walk.size, walk.getpixel((3, 1)), walk.getpixel((4, 2)), walk.getpixel((2, 2)), walk.getpixel((4, 4))),
                         ((8, 8), lime, lime, red, red))
        # Two to the right, and that hat is behind it.
        self.assertEqual((moved.size, moved.getbbox(), moved.getpixel((6, 2))), ((12, 8), (4, 0, 12, 8), red))
        self.assertEqual(bare.tobytes(), moved.tobytes())
        first, second = self.picture("hero_hit_5@bottom"), self.picture("hero_hit_6@bottom")
        self.assertEqual((first.size, first.getcolors()), ((8, 8), [(64, red)]))
        self.assertEqual(second.getpixel((3, 1)), lime)
        # On the sheet it lies 3 left and 1 below the middle of its area, and that is what it turns around.
        sparks = [self.picture(f"hero_spark_{number}@center") for number in (1, 2)]
        self.assertEqual([(spark.size, spark.getbbox()) for spark in sparks], [((6, 6), (2, 2, 6, 6)), ((8, 6), (4, 2, 8, 6))])

        self.assertEqual((self.picture("hero_jump_1@bottom").size, self.picture("hero_jump_1@bottom").getcolors()), ((8, 8), [(64, red)]))

        self.assertEqual(self.run_workflow("new", "--from", self.path, "--output", self.root / "hero.json")[0], 0)
        self.assertIn("walk-export", [node.id for node in load_workflow_document(self.root / "hero.json").nodes])

    def test_a_figure_comes_out_of_the_chosen_video_frames_only(self):
        self.path.write_text('output = "game"\n[animations.run]\nvideo = "run.mp4"\nframes = "9-24/4"\nscale = 0.5\nmin_area = 50\n')
        document = sprite_set_flow(self.path).document
        source = {wire.target.node_id: wire.source.node_id for wire in document.connections}
        cut = next(node for node in document.nodes if node.kind == "cut-out-frames")
        picked = document.node(source[cut.id])
        self.assertEqual((cut.config.min_area, picked.config.frames, source[picked.id]), (50, "9-24/4", "run-source"))

    def test_mistakes_are_named(self):
        for right, wrong, message in (
            ('like = "walk"', 'like = "wlk"', "hit.like names 'wlk'. There are: walk, hit"),
            ("scale = 1\n", "scael = 1\n", "animations.hit.scael: Extra inputs"),
            ("6 0 12 at", "4 0 12 at", "hit: There is no picture 4: they count from 5"),
            ("auto = true", "auto = true\nrows = 2", "animations.jump: Cut a sheet by columns and rows, by areas, or auto"),
            ('sheet = "flat.png"', 'video = "jump.mp4"', "animations.jump: A video is not a sheet, so it has no auto, background"),
        ):
            with self.subTest(wrong=wrong):
                self.path.write_text(FIGURE.replace(right, wrong))
                code, errors = self.run_workflow("validate", "--input", self.path)
                self.assertEqual(code, 1)
                self.assertIn(message, json.loads(errors)["message"])
        self.path.write_text(FIGURE.replace("max_width = 40", "max_width = 9"))
        code, errors = self.run_workflow("run", "--input", self.path, "--runs-root", self.root / "runs")
        self.assertEqual(code, 1)
        self.assertIn("is 12 by 8 pixels, larger than 9 by any height", errors)


if __name__ == "__main__":
    unittest.main()
