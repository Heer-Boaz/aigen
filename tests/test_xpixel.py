"""Exercise the actual postprocess routes with a CPU double for the optional model."""
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from aigen.cli import build_parser
from aigen.generation.image_batch_postprocess import ImageBatchPostprocessError, postprocess_image_batch
from aigen.generation.xpixel import XPIXEL_MODEL, XPixelError, XPixelSettings, XPixelizer, xpixel_components
from aigen.postprocess_tui_model import DOWNSCALE_OPERATION, PostprocessForm
from aigen.progress import SILENT_STATUS
from aigen.runtime_profiles import PROJECT_ROOT
from aigen.workflow_compilation import compile_workflow_run
from aigen.workflow_document_io import load_workflow_document
from aigen.workflow_execution import execute_workflow
from aigen.workflow_node_help import describe_nodes
from aigen.workflow_results import load_node_result
from aigen.workflow_saves import set_values
from aigen.workflow_script import Flow
from aigen.xpixel_commands import run_xpixel_command


class XPixelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "source.png"
        Image.new("RGBA", (16, 16), (90, 60, 200, 190)).save(self.source)
        self.calls = []
        self.loads = 0

        def load(session):
            self.loads += 1
            session.pipeline = self

        self.enterContext(patch.object(XPixelizer, "__init__", load))
        self.enterContext(patch.object(XPixelizer, "__exit__", return_value=None))
        self.enterContext(patch("aigen.workflow_provenance.xpixel_components", return_value=()))
        self.enterContext(patch("aigen.runtime_provenance.build_python_runtime_provenance",
                                return_value={"fingerprint": "cpu-test"}))

    def pixelate(self, image, *, target_long, outline_mode, transparent, seed):
        self.calls.append((target_long, outline_mode, transparent, seed))
        sbs = transparent == "rgba" or (transparent == "auto" and "A" in image.getbands())
        # A faulty model mask hides the entire color plane.
        output = Image.new("RGBA", (target_long, target_long), (10, 90, 210, 0 if sbs else 255))
        return SimpleNamespace(image=output, grid_w=output.width, grid_h=output.height, is_sbs=sbs, scale=8)

    def execute(self, graph, base_dir=None):
        compiled = compile_workflow_run(graph, base_dir=base_dir or self.root)
        return execute_workflow(compiled, runs_root=self.root / "runs", progress=SILENT_STATUS)

    def test_source_mask_restores_color_from_indexed_transparency(self):
        indexed = Image.new("P", (32, 32))
        indexed.putpalette([255, 0, 0, 0, 0, 0])
        indexed.paste(1, (16, 0, 32, 32))
        indexed.save(self.source, transparency=bytes([127, 128]))
        output = self.root / "out.png"
        with XPixelizer() as session:
            report = session.pixelize(self.source, output, XPixelSettings(long_side=16, transparency="source"))
        with Image.open(output) as image:
            self.assertEqual(image.getpixel((7, 0))[3], 0)
            self.assertEqual(image.getpixel((8, 0)), (10, 90, 210, 255))
        self.assertEqual(report["mask"], "source")
        self.assertEqual(self.calls, [(16, 3, "rgba", 42)])

    def test_single_and_sequence_share_one_session_and_keep_independent_seeds_and_timing(self):
        flow = Flow("Shared model")
        pic = flow.add("image-source", "source", path=str(self.source))
        flow.add("image-postprocess", "small", image=pic, long_side=32, outline=2, seed=7, model=XPIXEL_MODEL)
        other = flow.add("alpha-threshold", "opaque", image=pic, threshold=100)
        pair = flow.add("images-to-frames", "pair", images=[pic, other], fps=10)
        flow.add("frame-postprocess", "sequence", images=pair, model=XPIXEL_MODEL, transparency="source")
        graph = flow.document
        run = self.execute(graph)
        self.assertEqual(self.loads, 1)
        self.assertCountEqual(self.calls, [(32, 2, "auto", 7), (64, 3, "rgba", 42), (64, 3, "rgba", 42)])
        small = load_node_result(run.node_manifests["small"])
        sequence = load_node_result(run.node_manifests["sequence"])
        self.assertEqual(small.details.record_dir, sequence.details.record_dir)
        self.assertEqual(small.details.measured_outputs["image"]["report"]["width"], 32)
        self.assertEqual(sequence.outputs["images"].timeline.fps, 10)
        self.assertEqual(len(sequence.details.measured_outputs["images"]["report"]["frames"]), 2)
        replay = self.execute(set_values(graph, ["pair.fps=20"]))
        reused = load_node_result(replay.node_manifests["sequence"])
        self.assertEqual(reused.status, "reused")
        self.assertEqual(reused.outputs["images"].timeline.fps, 20)
        self.assertEqual(self.loads, 1)
        self.execute(set_values(graph, ["small.seed=8"]))
        self.assertEqual((self.loads, len(self.calls), self.calls[-1]), (2, 4, (32, 2, "auto", 8)))

    def test_directory_maps_once_per_distinct_file_and_reports_the_original_names(self):
        folder = self.root / "photos"
        folder.mkdir()
        (folder / "a.png").write_bytes(self.source.read_bytes())
        (folder / "b.png").write_bytes(self.source.read_bytes())
        Image.new("RGB", (16, 16)).save(folder / "c.jpg")
        flow = Flow("Folder")
        pics = flow.add("image-source", "source", mode="directory", path=str(folder))
        flow.add("image-postprocess", "sprites", model=XPIXEL_MODEL, image=pics, transparency="source")
        run = self.execute(flow.document)
        report = load_node_result(run.node_manifests["sprites"]).details.measured_outputs["image"]["report"]
        self.assertEqual((self.loads, len(self.calls)), (1, 2))
        self.assertEqual([report[k]["mask"] for k in ("a.png", "b.png", "c.jpg")], ["source", "source", "opaque"])

    def test_random_is_drawn_once_for_the_whole_sequence_and_saved_in_results(self):
        example = PROJECT_ROOT / "assets/workflows/xpixel.json"
        graph = load_workflow_document(example)
        graph = set_values(graph, ["dark.seed_mode=random"])
        with patch("aigen.workflow_compilation.secrets.randbits", return_value=131):
            run = self.execute(graph, example.parent)
        self.assertEqual(self.loads, 1)
        self.assertEqual(self.calls.count((32, 3, "auto", 131)), 3)
        dark = load_node_result(run.node_manifests["dark"])
        self.assertEqual(dark.details.effective_config["seed"], 131)
        self.assertEqual(graph.node("dark").config.seed_mode, "random")
        self.assertIn("grid", run.terminal_outputs)

    def test_batch_outputs_png_and_cleans_up_on_error(self):
        jpg = self.source.with_suffix(".jpg")
        Image.new("RGB", (16, 16)).save(jpg)
        out = self.root / "finished"
        opts = dict(model=XPIXEL_MODEL, progress=SILENT_STATUS)
        with self.assertRaisesRegex(ImageBatchPostprocessError, "duplicate"):
            postprocess_image_batch([jpg, self.source], out, **opts)
        with self.assertRaisesRegex(ImageBatchPostprocessError, "long_side"):
            postprocess_image_batch([jpg], out, long_side=97, **opts)
        self.assertFalse(out.exists())
        self.assertEqual(self.loads, 0)
        result = postprocess_image_batch([jpg], out, transparency="rgb", **opts)
        self.assertEqual(result.outputs, (out / "source.png",))
        self.assertEqual(self.calls, [(64, 3, "rgb", 42)])

    def test_form_round_trip_and_cli_help(self):
        form = PostprocessForm()
        for field, value in (("operation", DOWNSCALE_OPERATION), ("model", XPIXEL_MODEL),
                             ("input", str(self.source)), ("output_dir", str(self.root / "exports")),
                             ("pixel_size", "48"), ("outline", "2"), ("transparency", "source"), ("seed", "13")):
            form.set_value(form.field(field), value)
        self.assertEqual([f.name for f in form.fields[4:]], ["pixel_size", "outline", "transparency", "seed"])
        self.assertEqual(form.field("long_side").value, "2048")
        command, _ = form.generation_command()
        args = build_parser().parse_args(command[3:])
        out = StringIO()
        self.assertEqual(run_xpixel_command(args, out, StringIO(), progress=SILENT_STATUS), 0)
        self.assertEqual(json.loads(out.getvalue())["mask"], "source")
        self.assertTrue(args.output.is_file())
        self.assertEqual(self.calls, [(48, 2, "rgba", 13)])
        help_text = describe_nodes(["frame-postprocess", "image-postprocess"])
        self.assertEqual(help_text.count("transparency = 'auto'"), 2)
        self.assertEqual(help_text.count("cell_size = 16"), 2)

    def test_missing_optional_installation_has_an_actionable_error(self):
        with patch("aigen.generation.xpixel.find_spec", return_value=None):
            with self.assertRaisesRegex(XPixelError, "scripts/install_xpixel.sh"):
                xpixel_components()
