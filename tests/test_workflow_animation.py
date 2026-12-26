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
from aigen.workflow_property_widgets import PropertyInput, PropertySelect
from aigen.workflow_results import load_node_result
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
            compile_workflow_run(graph, target_node_ids=targets)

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
