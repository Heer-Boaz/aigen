from fractions import Fraction
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from aigen.progress import RuntimeStatus, SILENT_STATUS
from aigen.workflow_compilation import compile_workflow_run
from aigen.workflow_document_io import load_workflow_document, save_workflow_document
from aigen.workflow_edit_buffer import WorkflowEditBuffer
from aigen.workflow_execution import execute_workflow
from aigen.workflow_results import load_node_result
from aigen.workflow_script import Flow
from aigen.workflow_sources import WorkflowSourceStore


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        # Exercise the actual nodes without background telemetry or GPU probes.
        self.enterContext(patch.object(RuntimeStatus, "callback", return_value=SILENT_STATUS))

    def test_move_a_saved_flow_with_file_directory_and_export(self):
        project = self.root / "art pack"
        folder = project / "art"
        folder.mkdir(parents=True)
        Image.new("RGB", (4, 5), "blue").save(folder / "frame.png")
        flow = Flow("Portable inputs")
        first = flow.add("image-source", "first", path="art/frame.png")
        batch = flow.add("image-source", "rest", mode="directory", path="art")
        frames = flow.add("images-to-frames", images=[first, batch])
        sheet = flow.add("pack-sprite-sheet", images=frames, columns=2)
        flow.add("image-export", image=sheet, path="result", filename="both", replace=True)
        flow.save(project / "sheet.json")
        flow.run(runs_root=self.root / "runs")
        with Image.open(project / "result/both.png") as result:
            self.assertEqual(result.size, (8, 5))
            self.assertEqual(result.getpixel((1, 1))[:3], (0, 0, 255))
        moved = project.rename(self.root / "moved")
        Image.new("RGB", (4, 5), "red").save(moved / "art/frame.png")
        graph = load_workflow_document(moved / "sheet.json")
        compiled = compile_workflow_run(graph, base_dir=moved)
        execute_workflow(compiled, runs_root=self.root / "runs", progress=SILENT_STATUS)
        with Image.open(moved / "result/both.png") as result:
            for x in (1, 5):
                self.assertEqual(result.getpixel((x, 1))[:3], (255, 0, 0))
        self.assertFalse(project.exists())

    def test_missing_local_file_never_uses_an_unrelated_project_file(self):
        flow = Flow("Local only")
        flow.add("image-source", path="assets/workflows/animation-coin.png")
        with self.assertRaises(ValueError):
            compile_workflow_run(flow.document, base_dir=self.root)

    def test_replacing_a_source_keeps_the_old_snapshot_even_if_timestamps_match(self):
        source = self.root / "source.bin"
        source.write_bytes(b"before")
        stat = source.stat()
        store = WorkflowSourceStore(self.root / "snapshots")
        first = store.capture(source)
        source.write_bytes(b"after!")
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        changed = store.capture(source)
        self.assertEqual(first.path.read_bytes(), b"before")
        self.assertEqual(changed.path.read_bytes(), b"after!")

    def source(self, flow, name, image):
        path = self.root / f"{name}.png"
        image.save(path)
        return flow.add("image-source", name, path=str(path))

    def test_restacking_a_saved_canvas_keeps_positions_and_reuses_the_seam(self):
        flow = Flow("Stack")
        a = self.source(flow, "a", Image.new("RGB", (4, 3), "red"))
        b = self.source(flow, "b", Image.new("RGB", (4, 3), "blue"))
        seam = flow.add("optimal-seam", "seam", a=a, b=b, start="0 1", end="3 1")
        flow.add("compose-canvas", "screen", width=5, height=3, layers=[seam["image"], a],
                 positions={"seam": (0, 0), "a": (1, 0)})
        first = flow.run(runs_root=self.root)
        with Image.open(first.terminal_outputs["screen"]["image"].path) as image:
            self.assertEqual(image.getpixel((1, 2)), (255, 0, 0, 255))
        edit = WorkflowEditBuffer(flow.document)
        edit.reorder_connection(edit.document.incoming_connections()["screen"]["layers"][1].id, 0)
        path = self.root / "stack.json"
        save_workflow_document(edit.document, path)
        compiled = compile_workflow_run(load_workflow_document(path), base_dir=self.root)
        second = execute_workflow(compiled, runs_root=self.root, progress=SILENT_STATUS)
        self.assertEqual(load_node_result(second.node_manifests["seam"]).status, "reused")
        with Image.open(second.terminal_outputs["screen"]["image"].path) as image:
            self.assertEqual(image.getpixel((1, 2)), (0, 0, 255, 255))
            self.assertEqual(image.getpixel((4, 2)), (255, 0, 0, 255))

    def test_directory_keeps_both_seam_outputs_in_file_order(self):
        folder = self.root / "pieces"
        folder.mkdir()
        for color in ("red", "blue"):
            Image.new("RGB", (3, 3), color).save(folder / f"{color}.png")
        flow = Flow("Seam previews")
        a = flow.add("image-source", mode="directory", path=str(folder))
        b = self.source(flow, "base", Image.new("RGB", (3, 3), "white"))
        flow.add("optimal-seam", "cut", a=a, b=b, start="0 1", end="2 1")
        for _ in range(2):
            outputs = flow.run(runs_root=self.root).terminal_outputs["cut"]
            for port in ("image", "preview"):
                self.assertEqual(list(outputs[port].images), ["blue.png", "red.png"])
                with Image.open(outputs[port].images["blue.png"].path) as image:
                    pixel = (0, 0, 255, 255) if port == "image" else (255, 50, 105, 255)
                    self.assertEqual(image.getpixel((1, 1)), pixel)

    def test_lineup_preserves_scale_and_reveals_the_sprite_behind_a_jump(self):
        flow = Flow("Lineup")
        back = self.source(flow, "back", Image.new("RGBA", (32, 16), "red"))
        front = self.source(flow, "front", Image.new("RGBA", (32, 16), "blue"))
        airborne = Image.new("RGBA", (32, 16))
        airborne.paste("blue", (0, 0, 32, 8))
        jump = self.source(flow, "jump", airborne)
        tracks = []
        for poses in ([back], [front, jump]):
            frames = flow.add("images-to-frames", images=poses)
            tracks.append(flow.add("scale-frames", images=frames, factor=0.5, pixel_aspect="16:15"))
        flow.add("sprite-lineup", "view", images=tracks, width=30, height=32, display_width=32,
                 baseline=24, heights="2 3")
        output = flow.run(runs_root=self.root / "runs").terminal_outputs["view"]["images"]
        with Image.open(output.paths[0]) as stand, Image.open(output.paths[1]) as air:
            # The back sprite occupies x=0..15. Jumping uncovers its right edge.
            self.assertEqual(stand.getpixel((15, 23)), (0, 0, 255))
            self.assertEqual(air.getpixel((15, 23)), (255, 0, 0))
            self.assertEqual(air.getpixel((16, 23)), air.getpixel((0, 0)))
            # The top half of the 12-pixel front canvas stays at y=12..17.
            self.assertEqual(air.getpixel((25, 12)), (0, 0, 255))
            self.assertEqual(air.getpixel((25, 17)), (0, 0, 255))
            self.assertEqual(air.getpixel((25, 18)), air.getpixel((0, 0)))

    def test_grid_merges_two_rates_while_a_still_stays_in_place(self):
        flow = Flow("Two rates")
        red = self.source(flow, "red", Image.new("RGB", (2, 2), "red"))
        blue = self.source(flow, "blue", Image.new("RGB", (2, 2), "blue"))
        poses = flow.add("images-to-frames", images=[red, blue])
        fast = flow.add("time-frames", images=poses, fps=5, holds="1")
        slow = flow.add("time-frames", images=poses, fps=3, holds="1 2")
        flow.add("animation-grid", "grid", images=[fast, slow, red], columns=2, spacing=1, background="transparent")
        grid = flow.run(runs_root=self.root / "runs").terminal_outputs["grid"]["images"]
        self.assertEqual(grid.timeline.time_base, Fraction(1, 15))
        self.assertEqual(grid.timeline.pts, (0, 3, 5, 6, 9, 12))
        self.assertEqual(grid.timeline.duration, 1)
        for i, path in enumerate(grid.paths):
            with Image.open(path) as image:
                self.assertEqual(image.getpixel((0, 0))[2], 255 if i in (1, 2, 4) else 0)
                self.assertEqual(image.getpixel((4, 1))[2], 255 if i >= 2 else 0)
                self.assertEqual(image.getpixel((0, 4)), (255, 0, 0, 255))
                self.assertEqual(image.getpixel((4, 4))[3], 0)
