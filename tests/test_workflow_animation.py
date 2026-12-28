import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from aigen import image_tui
from aigen.progress import SILENT_STATUS
from aigen.runtime_profiles import PROJECT_ROOT
from aigen.workflow_batch import bind_directories
from aigen.workflow_compilation import compile_workflow_run
from aigen.workflow_document_io import load_workflow_document
from aigen.workflow_edit_buffer import WorkflowEditBuffer
from aigen.workflow_execution import execute_workflow
from aigen.workflow_graph import (
    AnimationNode, ImagesToFramesNode, ImageSourceConfig, ImageSourceNode, NodeKind, NodePortRef,
    WorkflowConnection, WorkflowGraph,
)
from aigen.workflow_media_results import export_media
from aigen.workflow_property_widgets import PropertyInput, PropertySelect, PropertyTextArea
from aigen.workflow_results import load_node_result
from aigen.workflow_saves import set_values
from aigen.workflow_script import Flow
from aigen.workflow_templates import animation_workflow_template, create_workflow_node
from test_workflow_properties import menu_command, open_editor, property_widget, select_node
from test_workflow_results_tui import finish_process


EXAMPLES = PROJECT_ROOT / "assets/workflows"


class AnimationWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def execute(self, graph, targets=None):
        compiled = compile_workflow_run(graph, target_node_ids=targets, base_dir=EXAMPLES)
        return execute_workflow(compiled, runs_root=self.root / "runs", progress=SILENT_STATUS)

    def test_examples_are_runnable_and_have_distinct_new_history(self):
        graph = animation_workflow_template()
        self.assertNotEqual(graph.workflow_id, animation_workflow_template().workflow_id)
        for kind in (NodeKind.INSPECT_SPRITE_SHEET, NodeKind.SPLIT_SPRITE_SHEET,
                     NodeKind.IMAGES_TO_FRAMES, NodeKind.PACK_SPRITE_SHEET,
                     NodeKind.FIT_FRAMES, NodeKind.INSPECT_FRAMES, NodeKind.COMPARE_FRAMES):
            self.assertIsInstance(create_workflow_node(kind), AnimationNode)
        run = self.execute(graph)
        regions = load_node_result(run.node_manifests["regions"]).details.measured_outputs["image"]["report"]
        self.assertEqual(regions["row_counts"], [4, 4, 4])
        with Image.open(run.terminal_outputs["pack"]["image"].path) as sheet:
            self.assertEqual(sheet.size, (384, 288))
            self.assertEqual(sheet.mode, "RGBA")
        report = load_node_result(run.node_manifests["compare"]).details.measured_outputs["image"]["report"]
        self.assertEqual((report["pairs"][-1]["from"], report["pairs"][-1]["to"]), (12, 1))
        inspect = load_node_result(run.node_manifests["inspect"]).details.measured_outputs["image"]["report"]
        self.assertEqual(len(inspect["frames"]), 12)
        self.assertEqual({row["bounds"][3] for row in inspect["frames"]}, {87})
        ab = self.execute(load_workflow_document(EXAMPLES / "animation-compare.json"))
        detail = load_node_result(ab.node_manifests["compare"]).details.measured_outputs["image"]["report"]
        self.assertEqual(detail["pairing"], "reference")
        self.assertEqual([(p["from"], p["to"]) for p in detail["pairs"]], [(n, n) for n in range(1, 13)])
        self.assertLess(detail["unchanged"], 12)
        folder = self.execute(load_workflow_document(EXAMPLES / "animation-directory.json"))
        with Image.open(folder.terminal_outputs["pack"]["image"].path) as strip:
            self.assertEqual(strip.size, (576, 96))

    def test_grid_cells_keep_order_size_and_transparency_across_directories_and_frames(self):
        flow = Flow("Grid with mixed inputs")
        for folder in ("a", "b"):
            (self.root / folder).mkdir()
        for i in (10, 2):
            Image.new("RGB", (4, i), (i, 0, 0)).save(self.root / "a" / f"{i}.png")
        tile = Image.new("P", (2, 1))
        tile.putpalette([255, 0, 0, 0, 255, 0])
        tile.putpixel((1, 0), 1)
        tile.save(self.root / "b/1.png", transparency=0)
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGBA", (3, 5), (0, 0, 255, 128)).save(self.root / "portrait.png", exif=exif)
        source = flow.add("image-source", path=str(self.root / "portrait.png"))
        a = flow.add("image-source", mode="directory", path=str(self.root / "a"))
        b = flow.add("image-source", mode="directory", path=str(self.root / "b"))
        frames = flow.add("images-to-frames", images=a)
        flow.add("comparison-grid", "grid", images=[b, a, frames, source], scale=3,
                 row_labels="First row\n\n Last row ", column_labels="Two sizes\nMore")
        run = self.execute(flow.document)
        grid = load_node_result(run.node_manifests["grid"])
        report = grid.details.measured_outputs["image"]["report"]
        self.assertEqual(report["rows"], ["First row", "Last row"])
        self.assertEqual(report["columns"], ["Two sizes", "More"])
        self.assertEqual([(c["row"], c["column"]) for c in report["cells"]], [(1, 1), (1, 2), (2, 1), (2, 2)])
        cells = [c["frames"] for c in report["cells"]]
        self.assertEqual([[f["size"] for f in cell] for cell in cells],
                         [[[2, 1]], [[4, 2], [4, 10]], [[4, 2], [4, 10]], [[5, 3]]])
        with Image.open(grid.outputs["image"].path) as image:
            x, y, right, bottom = cells[0][0]["box"]
            background = image.getpixel((x - 1, y))
            self.assertEqual(image.getpixel((x + 2, y)), background)
            self.assertEqual(image.getpixel((x + 3, y)), (0, 255, 0))
            self.assertEqual((right - x, bottom - y), (6, 3))
            self.assertEqual({f["box"][3] for cell in cells[:2] for f in cell}, {bottom})
            for frame, red in zip(cells[1], (2, 10)):
                self.assertEqual(image.getpixel(tuple(frame["box"][:2])), (red, 0, 0))
            self.assertEqual(image.getpixel(tuple(cells[3][0]["box"][:2])),
                             tuple((c * 127 + d * 128 + 127) // 255 for c, d in zip(background, (0, 0, 255))))

    def test_comparison_example_infers_axes_and_only_reuses_the_same_layout_and_pixels(self):
        editor = WorkflowEditBuffer(load_workflow_document(EXAMPLES / "comparison-grid.json"))
        def result():
            return load_node_result(self.execute(editor.document).node_manifests["grid"])
        grid = result()
        self.assertEqual([len(c["frames"]) for c in grid.details.measured_outputs["image"]["report"]["cells"]], [3] * 4)
        editor.update_node_config("cut", "fps", 24)
        self.assertEqual(result().status, "reused")
        for field, names, expected in (
            ("row_labels", "", (["1", "2"], ["20 px", "40 px"])),
            ("column_labels", "", (["1"], ["1", "2", "3", "4"])),
            ("row_labels", "One\nTwo", (["One", "Two"], ["1", "2"])),
        ):
            editor.update_node_config("grid", field, names)
            grid = result()
            self.assertEqual(grid.status, "completed")
            report = grid.details.measured_outputs["image"]["report"]
            self.assertEqual((report["rows"], report["columns"]), expected)
        editor.update_node_config("grid", "pivot", "center")
        row = result().details.measured_outputs["image"]["report"]["cells"][:2]
        self.assertEqual(len({f["box"][1] + f["box"][3] for c in row for f in c["frames"]}), 1)

    def test_rejects_mismatched_labels_during_compilation(self):
        editor = WorkflowEditBuffer(load_workflow_document(EXAMPLES / "comparison-grid.json"))
        editor.update_node_config("grid", "row_labels", "one\ntwo\nthree")
        with self.assertRaisesRegex(ValueError, "3 rows and 2 columns but 4 cells"):
            compile_workflow_run(editor.document, base_dir=EXAMPLES)
        editor.update_node_config("grid", "column_labels", "")
        with self.assertRaisesRegex(ValueError, "4 cells evenly over 3 labels"):
            compile_workflow_run(editor.document, base_dir=EXAMPLES)

    def test_rate_change_reuses_pixels_and_reports_but_exports_current_timing(self):
        editor = WorkflowEditBuffer(animation_workflow_template())
        first = self.execute(editor.document)
        editor.update_node_config("split", "fps", 24)
        second = self.execute(editor.document)
        for node in ("fit", "pack", "compare", "inspect"):
            self.assertEqual(load_node_result(second.node_manifests[node]).status, "reused")
        a = load_node_result(first.node_manifests["fit"]).outputs["images"]
        b = load_node_result(second.node_manifests["fit"]).outputs["images"]
        self.assertEqual(a.pixel_identity, b.pixel_identity)
        self.assertNotEqual(a.identity, b.identity)
        self.assertEqual((a.timeline.fps, b.timeline.fps), (12, 24))
        for node in ("fit", "pack", "compare", "inspect"):
            manifest = load_node_result(second.node_manifests[node])
            self.assertEqual(manifest.details.inputs["images"][0].timeline.fps, 24)
        archive = export_media(b, self.root / "frames.zip")
        with ZipFile(archive) as data:
            manifest = json.loads(data.read("frames.json"))
            self.assertEqual(manifest["timeline"]["time_base"], "1/24")
            self.assertEqual(len(manifest["paths"]), 12)
        editor.update_node_config("compare", "tolerance", 8)
        third = self.execute(editor.document, ("compare",))
        self.assertEqual(load_node_result(third.node_manifests["fit"]).status, "reused")
        self.assertEqual(load_node_result(third.node_manifests["compare"]).status, "completed")

    def test_auto_uses_detected_count_for_timing_and_batch_reports_keep_names(self):
        editor = WorkflowEditBuffer(animation_workflow_template())
        editor.update_node_config("split", "mode", "auto")
        editor.update_node_config("split", "rows", 1)
        result = self.execute(editor.document, ("split",))
        frames = result.terminal_outputs["split"]["images"]
        self.assertEqual(len(frames.paths), 12)
        self.assertEqual(frames.timeline.duration, 1)
        folder = self.root / "sheets"
        folder.mkdir()
        for name in ("sheet10.png", "sheet2.png"):
            (folder / name).write_bytes((EXAMPLES / "animation-coin.png").read_bytes())
        editor.update_node_config("sheet", "mode", "directory")
        editor.update_node_config("sheet", "path", str(folder))
        for status in ("completed", "reused"):
            result = self.execute(editor.document, ("regions",))
            manifest = load_node_result(result.node_manifests["regions"])
            self.assertEqual(manifest.status, status)
            self.assertEqual(list(manifest.outputs["image"].images), ["sheet2.png", "sheet10.png"])
            reports = manifest.details.measured_outputs["image"]["report"]
            self.assertEqual(reports["sheet2.png"]["row_counts"], [4, 4, 4])
            self.assertEqual(reports["sheet10.png"], reports["sheet2.png"])

    def test_multiple_directories_follow_connection_order_and_collapse_to_one_export(self):
        sources = []
        edges = []
        for i, name in enumerate(("later", "earlier")):
            directory = self.root / name
            directory.mkdir()
            for j in (2, 1):
                Image.new("RGB", (4, 6), (10 * i + j, 0, 0)).save(directory / f"{j}.png")
            sources.append(ImageSourceNode(id=name, title=name, config=ImageSourceConfig(
                mode="directory", path=str(directory))))
            edges.append(WorkflowConnection(id=f"route{i}", source=NodePortRef(node_id=name, port="image"),
                target=NodePortRef(node_id="collect", port="images"), order=1-i))
        collect = ImagesToFramesNode(id="collect", title="Frames")
        graph = WorkflowGraph(name="Combine", nodes=(*sources, collect), connections=tuple(edges))
        colors = []
        for file in self.execute(graph).terminal_outputs["collect"]["images"].paths:
            with Image.open(file) as frame:
                colors.append(frame.getpixel((0, 0))[0])
        self.assertEqual(colors, [11, 12, 1, 2])
        graph = load_workflow_document(EXAMPLES / "animation-directory.json")
        graph, targets = bind_directories(graph, ("pack",), input_dir=self.root / "earlier",
                                          output_dir=self.root / "out", source="source")
        self.execute(graph, targets)
        self.assertEqual(list((self.root / "out").iterdir()), [self.root / "out" / "pack.png"])
        with self.assertRaisesRegex(ValueError, "already exists"):
            compile_workflow_run(graph, target_node_ids=targets, base_dir=EXAMPLES)

    def test_rejects_directory_as_single_sheet_or_reference(self):
        graph = load_workflow_document(EXAMPLES / "animation-compare.json")
        editor = WorkflowEditBuffer(graph)
        editor.update_node_config("original", "mode", "directory")
        editor.update_node_config("original", "path", "animation-input")
        with self.assertRaisesRegex(ValueError, "single image"):
            compile_workflow_run(editor.document, base_dir=EXAMPLES)
        direct = WorkflowConnection(id="direct", source=NodePortRef(node_id="original", port="image"),
                                    target=NodePortRef(node_id="compare", port="reference"))
        graph = WorkflowGraph(name="Static reference", nodes=editor.document.nodes,
            connections=(*(wire for wire in graph.connections if wire.source.node_id != "before"), direct))
        with self.assertRaisesRegex(ValueError, "Images to frames"):
            compile_workflow_run(graph, target_node_ids=("compare",), base_dir=EXAMPLES)


class AnimationEditorTests(unittest.IsolatedAsyncioTestCase):
    async def test_gif_example_runs_from_the_editor_and_opens_as_video(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "animation-coin.png").write_bytes((EXAMPLES / "animation-coin.png").read_bytes())
        graph = load_workflow_document(EXAMPLES / "animation-gif.json")
        graph = set_values(graph, [f"gif.path={root}"])
        with patch.object(image_tui, "DEFAULT_WORKFLOW_RUNS_ROOT", root / "runs"):
            async with open_editor(graph, root) as (app, editor, pilot, _):
                await select_node(app, editor, pilot, "gif")
                property_widget(editor, PropertyInput, "scale").value = "3"
                await pilot.press("f5")
                await pilot.pause()
                await finish_process(app, pilot)
                await menu_command(app, pilot, "results", context=True)
                await app.screen.workers.wait_for_complete()
                video = load_node_result(app.screen.manifest_path).outputs["video"]
                self.assertEqual(video.path, str(root / "coin.gif"))
                self.assertEqual((video.info.width, video.info.height, video.info.frames), (576, 288, 24))
                self.assertEqual(video.info.timeline.duration, 1)

    async def test_lineup_and_animation_grid_in_editor(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "animation-coin.png").write_bytes((EXAMPLES / "animation-coin.png").read_bytes())
        graph = load_workflow_document(EXAMPLES / "animation-grid.json")
        graph = set_values(graph, [f"gif.path={root}"])
        with patch.object(image_tui, "DEFAULT_WORKFLOW_RUNS_ROOT", root / "runs"):
            async with open_editor(graph, root) as (app, editor, pilot, path):
                await select_node(app, editor, pilot, "near")
                property_widget(editor, PropertyInput, "reference_height").value = "84"
                property_widget(editor, PropertyTextArea, "names").text = "Slow\nFast"
                await pilot.press("ctrl+s")
                await pilot.pause()
                near = load_workflow_document(path).node("near").config
                self.assertEqual((near.reference_height, near.names), (84, "Slow\nFast"))
                await select_node(app, editor, pilot, "grid")
                property_widget(editor, PropertyInput, "columns").value = "1"
                await pilot.press("f5")
                await pilot.pause()
                await finish_process(app, pilot)
                with Image.open(root / "comparison.gif") as gif:
                    self.assertEqual((gif.size, gif.n_frames), ((320, 484), 24))

    async def test_comparison_grid_labels_are_multiline_and_saved(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        graph = load_workflow_document(EXAMPLES / "comparison-grid.json")
        async with open_editor(graph, root) as (app, editor, pilot, path):
            await select_node(app, editor, pilot, "grid")
            for field, names in (("row_labels", "First filter\nSecond filter"), ("column_labels", "Small\nLarge")):
                widget = property_widget(editor, PropertyTextArea, field)
                widget.focus()
                widget.text = names
                await pilot.press("ctrl+s")
                await pilot.pause()
                self.assertEqual(getattr(load_workflow_document(path).node("grid").config, field), names)

    async def test_real_editor_run_and_report_details(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        with patch.object(image_tui, "DEFAULT_WORKFLOW_RUNS_ROOT", root / "runs"):
            async with open_editor(animation_workflow_template(), root) as (app, editor, pilot, _):
                await select_node(app, editor, pilot, "fit")
                anchor = property_widget(editor, PropertySelect, "anchor")
                self.assertEqual(anchor.value, "bottom")
                anchor.value = "base"
                await pilot.pause()
                self.assertEqual(app.workflow_buffer.document.node("fit").config.anchor, "base")
                await select_node(app, editor, pilot, "compare")
                property_widget(editor, PropertyInput, "tolerance").value = "5"
                await pilot.press("f5")
                await pilot.pause()
                await finish_process(app, pilot)
                await menu_command(app, pilot, "results", context=True)
                await app.screen.workers.wait_for_complete()
                result = load_node_result(app.screen.manifest_path)
                report = result.details.measured_outputs["image"]["report"]
                self.assertEqual(report["tolerance"], 5)
                self.assertEqual(len(report["pairs"]), 12)
