from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from aigen.background_removal import remove_flat_background
from aigen.generation.image_transforms import apply_alpha_threshold, color_transfer, reduce_palette
from aigen.image_io import fit_image_canvas
from aigen.progress import SILENT_STATUS
from aigen.workflow_batch import bind_directories
from aigen.workflow_compilation import compile_workflow_run
from aigen.workflow_edit_buffer import WorkflowEditBuffer
from aigen.workflow_execution import execute_workflow
from aigen.workflow_graph import (
    ImageSourceConfig, ImageSourceNode, ResizeNode, ColorTransferConfig, NodeKind, NodePortRef, ResizeConfig, WorkflowConnection, WorkflowGraph,
)
from aigen.workflow_results import load_node_result, resolve_image_result
from aigen.workflow_templates import create_workflow_node


class WorkflowImageTransformTests(unittest.TestCase):
    def test_resize_modes_and_one_axis_sizing(self):
        image = Image.new("RGB", (4, 8), "blue")
        image.paste("red", (0, 0, 4, 2))
        default = ResizeConfig(width=4, height=4)
        self.assertEqual(fit_image_canvas(image, (4, 4), default.mode).size, (2, 4))
        padded = fit_image_canvas(image, (4, 4), "pad", pad_color=None)
        self.assertEqual(padded.size, (4, 4))
        self.assertEqual(padded.getpixel((0, 2)), (0, 0, 0, 0))
        self.assertEqual(padded.getpixel((1, 2))[3], 255)
        cropped = fit_image_canvas(image, (4, 4), "crop")
        self.assertEqual(cropped.size, (4, 4))
        self.assertEqual(cropped.getpixel((1, 0)), (0, 0, 255))
        self.assertEqual(fit_image_canvas(image, (0, 6), "fit").size, (3, 6))
        self.assertEqual(fit_image_canvas(image, (3, 0), "pad").size, (3, 6))
        with self.assertRaisesRegex(ValueError, "positive width or height"):
            ResizeConfig(width=0, height=0)

    def test_very_narrow_images_keep_one_pixel_and_preserve_alpha(self):
        image = Image.new("RGBA", (2, 100), (10, 20, 30, 125))
        self.assertEqual(fit_image_canvas(image, (2, 2), "fit").size, (1, 2))
        padded = fit_image_canvas(image, (3, 2), "pad", pad_color=None)
        self.assertEqual(list(padded.getchannel("A").tobytes()), [0, 125, 0] * 2)

    def test_removes_signed_cast_without_losing_native_detail(self):
        source = Image.new("RGB", (128, 128), (100, 120, 140))
        native = np.empty((32, 32, 3), dtype=np.uint8)
        native[::2] = (120, 40, 100)
        native[1::2] = (200, 120, 180)
        corrected = color_transfer(source, Image.fromarray(native), sigma=5, strength=1)
        assert corrected.size == (32, 32)
        assert corrected.getpixel((16, 16)) == (60, 80, 100)
        assert corrected.getpixel((16, 17)) == (140, 160, 180)

    def test_hidden_rgb_is_excluded_and_target_alpha_survives(self):
        source = Image.new("RGBA", (7, 7), (250, 0, 0, 0))
        source.putpixel((3, 3), (40, 100, 160, 255))
        target = Image.new("RGBA", source.size, (100, 100, 100, 125))
        result = color_transfer(source, target, sigma=2, strength=0.5)
        assert result.getpixel((3, 3)) == (70, 100, 130, 125)
        assert color_transfer(source, target, sigma=1, strength=0) is target

    def test_alpha_threshold_preserves_rgb_and_handles_indexed_transparency(self):
        image = Image.new("RGBA", (6, 1), (255, 247, 25, 3))
        image.putalpha(Image.frombytes("L", image.size, bytes([0, 3, 127, 128, 254, 255])))
        result = apply_alpha_threshold(image, 128)
        self.assertEqual(result.getpixel((1, 0)), (255, 247, 25, 0))
        self.assertEqual(result.getpixel((3, 0)), (255, 247, 25, 255))
        self.assertEqual(result.getchannel("A").tobytes(), bytes([0, 0, 0, 255, 255, 255]))
        indexed = Image.new("P", (1, 1))
        indexed.putpalette([10, 20, 30])
        indexed.info["transparency"] = bytes([3])
        self.assertEqual(apply_alpha_threshold(indexed, 4).getpixel((0, 0)), (10, 20, 30, 0))
        opaque = Image.new("RGB", (1, 1))
        self.assertIs(apply_alpha_threshold(opaque, 255), opaque)

    def test_a_flat_background_goes_and_outlines_in_its_color_stay(self):
        sheet = Image.new("RGB", (12, 12), (4, 8, 12))
        # A closed ring with an eye of the background color in it, and a speck at the edge that is not the background.
        sheet.paste("red", (3, 3, 9, 9))
        sheet.paste((4, 8, 12), (5, 5, 7, 7))
        sheet.putpixel((0, 0), (6, 8, 12))
        def visible(*settings):
            alpha = np.asarray(remove_flat_background(sheet, *settings))[..., 3] > 0
            return int(alpha.sum()), bool(alpha[0, 0]), bool(alpha[5, 5])
        self.assertEqual(visible(0, False), (37, True, True))
        self.assertEqual(visible(2, False), (36, False, True))
        self.assertEqual(visible(0, True), (33, True, False))
        with self.assertRaisesRegex(ValueError, "no background color"):
            remove_flat_background(remove_flat_background(sheet, 2, False), 0, False)

    def test_palette_limits_rgb_independent_of_alpha(self):
        pixels = np.arange(256, dtype=np.uint8).reshape(8, 8, 4)
        result = np.asarray(reduce_palette(Image.fromarray(pixels), 4))
        assert np.array_equal(result[:, :, 3], pixels[:, :, 3])
        assert len(np.unique(result[:, :, :3].reshape(-1, 3), axis=0)) <= 4

    def test_folder_batch_selects_source_and_target(self):
        tmp_path = Path(self.enterContext(TemporaryDirectory()))
        inputs = tmp_path / "in"
        inputs.mkdir()
        outputs = tmp_path / "out"
        for name in ("one 1.PNG", "two.webp"):
            Image.new("RGBA", (10, 10), (100, 50, 0, 128)).save(inputs / name, lossless=True)
        reference = tmp_path / "reference.png"
        Image.new("RGB", (4, 4), (0, 50, 100)).save(reference)
        nodes = [create_workflow_node(kind, node_id=name) for name, kind in (
            ("fixed", NodeKind.IMAGE_SOURCE), ("input", NodeKind.IMAGE_SOURCE),
            ("size", NodeKind.RESIZE), ("transfer", NodeKind.COLOR_TRANSFER),
            ("alpha", NodeKind.ALPHA_THRESHOLD), ("palette", NodeKind.PALETTE_REDUCTION),
        )]
        nodes[0] = nodes[0].model_copy(update={"config": nodes[0].config.model_copy(update={"path": str(reference)})})
        nodes[2] = nodes[2].model_copy(update={"config": ResizeConfig(width=8, height=6, mode="stretch")})
        nodes[3] = nodes[3].model_copy(update={"config": ColorTransferConfig(strength=0.5)})
        wires = tuple(WorkflowConnection(
            id=f"w{i}", source=NodePortRef(node_id=start, port="image"),
            target=NodePortRef(node_id=end, port=port),
        ) for i, (start, end, port) in enumerate((
            ("input", "size", "image"), ("fixed", "transfer", "source"),
            ("size", "transfer", "target"), ("transfer", "alpha", "image"), ("alpha", "palette", "image"),
        )))
        graph = WorkflowGraph(name="Batch", nodes=tuple(nodes), connections=wires)
        bound, targets = bind_directories(graph, ("transfer",), input_dir=inputs,
                                          output_dir=outputs, source="input")
        workflow = compile_workflow_run(bound, target_node_ids=targets, base_dir=tmp_path)
        assert "palette" not in workflow.nodes
        execute_workflow(workflow, runs_root=tmp_path / "runs", progress=SILENT_STATUS)
        assert sorted(p.name for p in outputs.iterdir()) == ["one 1.PNG", "two.webp"]
        for path in outputs.iterdir():
            with Image.open(path) as image:
                assert image.size == (8, 6)
                assert image.getpixel((0, 0)) == (50, 50, 50, 128)
        with self.assertRaisesRegex(ValueError, "already exists"):
            compile_workflow_run(bound, target_node_ids=targets, base_dir=tmp_path)

        editor = WorkflowEditBuffer(bound)
        for threshold, alpha, status in ((128, 255, "completed"), (129, 0, "completed"), (128, 255, "reused")):
            editor.update_node_config("alpha", "threshold", threshold)
            workflow = compile_workflow_run(editor.document, target_node_ids=("alpha",), base_dir=tmp_path)
            run = execute_workflow(workflow, runs_root=tmp_path / "runs", progress=SILENT_STATUS)
            self.assertEqual(load_node_result(run.node_manifests["transfer"]).status, "reused")
            self.assertEqual(load_node_result(run.node_manifests["alpha"]).status, status)
            for item in run.terminal_outputs["alpha"]["image"].images.values():
                with Image.open(item.path) as image:
                    self.assertEqual(image.getpixel((0, 0)), (50, 50, 50, alpha))

    def test_indexed_transparency_survives_resize_and_quantization(self):
        image = Image.new("P", (2, 1))
        image.putpalette([255, 0, 0, 0, 0, 255])
        image.info["transparency"] = 0
        image.putpixel((1, 0), 1)
        resized = fit_image_canvas(image, (8, 4), "fit")
        reduced = reduce_palette(resized, 2)
        assert reduced.getchannel("A").tobytes() == resized.getchannel("A").tobytes()
        assert reduced.getpixel((0, 0))[3] == 0
        assert reduced.getpixel((7, 0)) == (0, 0, 255, 255)

    def test_directory_reuses_unchanged_files_and_retains_result_names(self):
        tmp_path = Path(self.enterContext(TemporaryDirectory()))
        inputs = tmp_path / "in"
        inputs.mkdir()
        for name in ("first.png", "copy.png"):
            Image.new("RGB", (4, 4), "red").save(inputs / name)
        graph = WorkflowGraph(name="Reuse", nodes=(
            ImageSourceNode(id="source", title="Input", config=ImageSourceConfig(path="in", mode="directory")),
            ResizeNode(id="scale", title="Resize", config=ResizeConfig(width=3, height=3)),
        ), connections=(WorkflowConnection(id="w", source=NodePortRef(node_id="source", port="image"),
                                           target=NodePortRef(node_id="scale", port="image")),))
        with patch("aigen.image_io.fit_image_canvas", wraps=fit_image_canvas) as resize:
            for index in range(2):
                if index:
                    Image.new("RGB", (4, 4), "blue").save(inputs / "copy.png")
                workflow = compile_workflow_run(graph, base_dir=tmp_path)
                result = execute_workflow(workflow, runs_root=tmp_path / "runs", progress=SILENT_STATUS)
                assert resize.call_count == index + 1
                assert set(result.node_manifests) == {"source", "scale"}
        path = result.node_manifests["scale"]
        manifest = load_node_result(path)
        for name, color in (("first.png", (255, 0, 0)), ("copy.png", (0, 0, 255))):
            candidate = manifest.candidate(path, "image", name)
            assert candidate.title == name
            with Image.open(resolve_image_result(candidate.reference).path) as pixels:
                assert pixels.getpixel((0, 0)) == color
