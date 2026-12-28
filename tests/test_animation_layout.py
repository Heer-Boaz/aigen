from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from aigen.animation_layout import sprite_lineup
from aigen.progress import SILENT_STATUS
from aigen.runtime_profiles import PROJECT_ROOT
from aigen.workflow_compilation import compile_workflow_run
from aigen.workflow_document_io import load_workflow_document
from aigen.workflow_execution import execute_workflow, WorkflowExecutionError
from aigen.workflow_graph import SpriteLineupConfig
from aigen.workflow_results import load_node_result
from aigen.workflow_saves import set_values
from aigen.workflow_script import Flow


class AnimationLayoutTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.flow = Flow("Screen test")

    def source(self, name, size, color):
        path = self.root / (name + ".png")
        Image.new("RGBA", size, color).save(path)
        return self.flow.add("image-source", name, path=str(path))

    def execute(self, graph, base_dir=None):
        run = execute_workflow(compile_workflow_run(graph, base_dir=base_dir or self.root),
                               runs_root=self.root / "runs", progress=SILENT_STATUS)
        return run.node_manifests

    def test_examples_render_a_single_screen_and_a_timed_grid(self):
        examples = PROJECT_ROOT / "assets/workflows"
        lineup = self.execute(load_workflow_document(examples / "sprite-lineup.json"), examples)
        with Image.open(load_node_result(lineup["still"]).outputs["image"].path) as screen:
            self.assertEqual(screen.size, (640, 480))
        report = load_node_result(lineup["lineup"]).details.measured_outputs["images"]["report"]
        self.assertEqual([sprite["size"][1] for sprite in report["sprites"]], [64, 80, 96])
        doc = load_workflow_document(examples / "animation-grid.json")
        run = self.execute(set_values(doc, [f"gif.path={self.root}"]), examples)
        grid = load_node_result(run["grid"]).outputs["images"]
        self.assertEqual(grid.timeline.duration, 1)
        self.assertEqual(len(grid.paths), 24)
        with Image.open(self.root / "comparison.gif") as gif:
            self.assertEqual((gif.size, gif.n_frames), ((644, 240), 24))

    def test_relative_heights_use_game_pixels_before_display_scaling(self):
        a = self.source("a", (2, 4), "red")
        b = self.source("b", (2, 8), "blue")
        self.flow.add("sprite-lineup", "view", images=[a, b], width=32, height=24, display_width=64, display_height=36,
                      reference_height=8, heights="1 1.5", baseline=24, crop_height=30)
        node = load_node_result(self.execute(self.flow.document)["view"])
        sprites = node.details.measured_outputs["images"]["report"]["sprites"]
        self.assertEqual([sprite["size"] for sprite in sprites], [[4, 8], [3, 12]])
        self.assertEqual([sprite["box"] for sprite in sprites], [[12, 12, 20, 24], [45, 6, 51, 24]])
        self.assertEqual(sprites[1]["screen_fraction"], .5)
        with Image.open(node.outputs["images"].paths[0]) as image:
            self.assertEqual(image.size, (64, 30))
            self.assertEqual(image.getpixel((12, 12)), (255, 0, 0))
            self.assertEqual(image.getpixel((50, 23)), (0, 0, 255))
            self.assertEqual(image.getpixel((16, 24)), image.getpixel((48, 24)))

    def test_grid_merges_exact_changes_and_invalidates_timing_only_edits(self):
        left = self.source("left", (2, 2), "red")
        right = self.source("right", (2, 2), "blue")
        original = self.flow.add("images-to-frames", images=[left, right])
        a = self.flow.add("time-frames", "a", images=original, fps=5, holds="1")
        b = self.flow.add("time-frames", "b", images=original, fps=3, holds="1 2")
        self.flow.add("animation-grid", "grid", images=[a, b, left], columns=2, spacing=1, background="transparent")
        graph = self.flow.document
        grid = load_node_result(self.execute(graph)["grid"]).outputs["images"]
        self.assertEqual(grid.timeline.time_base, Fraction(1, 15))
        self.assertEqual(grid.timeline.pts, (0, 3, 5, 6, 9, 12))
        self.assertEqual(grid.timeline.durations, (3, 2, 1, 3, 3, 3))
        for i, path in enumerate(grid.paths):
            with Image.open(path) as image:
                self.assertEqual(image.size, (5, 5))
                self.assertEqual(image.getpixel((0, 0))[2], 255 if i in (1, 2, 4) else 0)
                self.assertEqual(image.getpixel((4, 1))[2], 255 if i >= 2 else 0)
                self.assertEqual(image.getpixel((0, 4)), (255, 0, 0, 255))
                self.assertEqual(image.getpixel((4, 4))[3], 0)
        self.assertEqual(load_node_result(self.execute(graph)["grid"]).status, "reused")
        changed = load_node_result(self.execute(set_values(graph, ["b.holds=1 1"]))["grid"])
        self.assertEqual(changed.status, "completed")
        self.assertEqual(changed.outputs["images"].timeline.duration, Fraction(2, 3))

    def test_grid_restores_its_color_before_blending_a_changed_cell(self):
        red = self.source("red", (2, 2), "red")
        faded = self.source("faded", (2, 2), (0, 0, 255, 128))
        empty = self.source("empty", (2, 2), None)
        seq = self.flow.add("images-to-frames", images=[red, faded, empty], fps=24)
        self.flow.add("animation-grid", "grid", images=[seq, red], spacing=1, background="#ffffff")
        paths = load_node_result(self.execute(self.flow.document)["grid"]).outputs["images"].paths
        self.assertEqual(len(paths), 3)
        for path, color in zip(paths, ((255, 0, 0), (127, 127, 255), (255, 255, 255))):
            with Image.open(path) as frame:
                self.assertEqual(frame.getpixel((1, 0)), color)
                self.assertEqual(frame.getpixel((2, 0)), (255, 255, 255))
                self.assertEqual(frame.getpixel((3, 0)), (255, 0, 0))

    def test_overlapping_lineup_reveals_the_previous_sprite_when_the_front_one_moves(self):
        red = self.source("red", (8, 4), "red")
        blue = self.source("blue", (8, 4), "blue")
        empty = self.source("empty", (8, 4), None)
        seq = self.flow.add("images-to-frames", images=[blue, empty], fps=24)
        self.flow.add("sprite-lineup", "view", images=[red, seq], width=12, height=8, baseline=6)
        paths = load_node_result(self.execute(self.flow.document)["view"]).outputs["images"].paths
        with Image.open(paths[0]) as before, Image.open(paths[1]) as after:
            self.assertEqual(before.getpixel((5, 3)), (0, 0, 255))
            self.assertEqual(after.getpixel((5, 3)), (255, 0, 0))
            self.assertEqual(after.getpixel((9, 3)), before.getpixel((9, 0)))

    def test_motion_never_fits_visible_ink_or_leaves_a_trail(self):
        a = self.source("a", (4, 6), "red")
        b = self.source("b", (4, 6), None)
        with Image.open(self.root / "b.png") as partial:
            partial.putpixel((2, 2), (25, 30, 50, 255))
            partial.save(self.root / "b.png")
        seq = self.flow.add("images-to-frames", images=[a, b], fps=30)
        self.flow.add("sprite-lineup", "panel", images=seq, width=12, height=16, reference_height=12, baseline=14)
        frames = load_node_result(self.execute(self.flow.document)["panel"]).outputs["images"]
        self.assertEqual(frames.timeline.duration, Fraction(1, 15))
        with Image.open(frames.paths[1]) as image:
            self.assertEqual(image.getpixel((6, 6)), (25, 30, 50))
            self.assertEqual(image.getpixel((6, 13)), image.getpixel((0, 0)))

    def test_reject_invalid_placements_and_changing_canvas(self):
        for fields, reason in (({"heights": "9"}, "Heights"), ({"heights": "1 nan"}, "Heights"),
                               ({"names": "One"}, "Names"), ({"inset": 160}, "insets"),
                               ({"baseline": 20, "crop_height": 10}, "Baseline")):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, reason):
                sprite_lineup([(5, 8), (6, 7)], SpriteLineupConfig(**fields))
        a = self.source("a", (2, 2), "red")
        b = self.source("b", (3, 2), "blue")
        seq = self.flow.add("images-to-frames", images=[a, b])
        self.flow.add("animation-grid", images=seq)
        with self.assertRaisesRegex(WorkflowExecutionError, "Fit frames"):
            self.execute(self.flow.document)

    def test_canvas_bottom_retains_airborne_rows_and_centers_an_odd_canvas(self):
        a = self.source("a", (3, 8), "red")
        b = self.source("b", (2, 5), None)
        with Image.open(self.root / "b.png") as jump:
            jump.putpixel((1, 2), (40, 50, 60, 255))
            jump.save(self.root / "b.png")
        seq = self.flow.add("images-to-frames", images=[a, b])
        self.flow.add("fit-frames", "cells", images=seq, anchor="canvas-bottom", width=8, height=8)
        paths = load_node_result(self.execute(self.flow.document)["cells"]).outputs["images"].paths
        with Image.open(paths[0]) as stand, Image.open(paths[1]) as jump:
            self.assertEqual(stand.getbbox(), (3, 0, 6, 8))
            self.assertEqual(jump.getbbox(), (4, 5, 5, 6))

    def test_pixel_aspect_matches_explicit_horizontal_correction(self):
        image = self.source("a", (32, 24), "red")
        with Image.open(self.root / "a.png") as pixels:
            pixels.paste((50, 100, 150, 128), (3, 0, 18, 19))
            pixels.save(self.root / "a.png")
        seq = self.flow.add("images-to-frames", images=image)
        self.flow.add("scale-frames", "corrected", images=seq, factor=.5, pixel_aspect="16:15", keep_pivot=True)
        resized = self.flow.add("resize", image=image, width=30, height=24, mode="stretch")
        other = self.flow.add("images-to-frames", images=resized)
        self.flow.add("scale-frames", "explicit", images=other, factor=.5, keep_pivot=True)
        run = self.execute(self.flow.document)
        a, b = [load_node_result(run[key]).outputs["images"] for key in ("corrected", "explicit")]
        self.assertEqual(a.frame_sha256s, b.frame_sha256s)
