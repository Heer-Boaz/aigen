from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageSequence
from textual.widgets import Button, Input, Select
from textual_image.widget import HalfcellImage

from aigen.frame_export import export_frame_sequence
from aigen.manifest_io import sha256_file
from aigen.media_timing import FrameTimeline
from aigen.progress import SILENT_STATUS
from aigen.workflow_artifacts import ImageSequenceArtifact
from aigen.workflow_compilation import compile_workflow_run
from aigen.workflow_document_io import load_workflow_document
from aigen.workflow_execution import execute_workflow
from aigen.workflow_frame_player import FramePlayer, FrameScrubber
from aigen.workflow_media_results import export_media, frame_thumbnail
from aigen.workflow_results import load_node_result
from aigen.workflow_results_tui import WorkflowResults
from aigen.workflow_saves import frames_overview, parse_saves, save_results
from aigen.workflow_templates import animation_workflow_template
from test_workflow_properties import open_editor


class AnimatedExportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.a, self.b = self.root / "a.png", self.root / "b.png"
        image = Image.new("RGBA", (11, 9))
        image.putpixel((6, 3), (255, 0, 0, 127))
        image.save(self.a)
        image = Image.new("P", (11, 9), 0)
        image.putpalette([0, 0, 0, 0, 255, 0])
        image.putpixel((5, 4), 1)
        image.save(self.b, transparency=0)

    def frames(self):
        files = self.a, self.a, self.b, self.a
        return ImageSequenceArtifact(
            paths=tuple(str(file) for file in files), frame_sha256s=tuple(map(sha256_file, files)),
            identity="frames", timeline=FrameTimeline(time_base=Fraction(1, 60), pts=(0, 1, 4, 6), durations=(1, 3, 2, 7)),
        )

    def test_lossless_transparent_loop_keeps_duplicate_frames_and_last_hold(self):
        frames = self.frames()
        dest = export_media(frames, self.root / "loop.apng")
        with Image.open(dest) as loop:
            self.assertEqual((loop.size, loop.n_frames, loop.info["loop"]), ((11, 9), 4, 0))
            for frame, file, ticks in zip(ImageSequence.Iterator(loop), frames.paths, frames.timeline.durations, strict=True):
                with Image.open(file) as expected:
                    self.assertEqual(frame.convert("RGBA").tobytes(), expected.convert("RGBA").tobytes())
                self.assertAlmostEqual(frame.info["duration"], ticks * 1000 / 60)
        with self.assertRaises(FileExistsError):
            export_media(frames, dest)

    def test_bad_frame_never_replaces_existing_export(self):
        frames = self.frames()
        dest = self.root / "loop.apng"
        dest.write_bytes(b"keep")
        Image.new("RGB", (10, 9)).save(self.b)
        with self.assertRaisesRegex(ValueError, "changed"):
            export_frame_sequence(frames, dest, replace=True)
        with self.assertRaisesRegex(ValueError, "Fit frames"):
            export_frame_sequence(self.frames(), dest, replace=True)
        with self.assertRaisesRegex(ValueError, "timed"):
            export_media(frames.model_copy(update={"timeline": None}), dest)
        self.assertEqual(dest.read_bytes(), b"keep")
        self.assertFalse(list(self.root.glob(".aigen-export-*")))

    def test_save_routes_frames_to_loop_archive_and_overview(self):
        doc = animation_workflow_template()
        run = execute_workflow(compile_workflow_run(doc, target_node_ids=("fit",), base_dir=self.root),
                               runs_root=self.root / "runs", progress=SILENT_STATUS)
        paths = [self.root / f"demo.{ext}" for ext in ("apng", "zip", "png", "gif")]
        selections = parse_saves(doc, [f"fit={path}" for path in paths])
        save_results(run.node_manifests, selections)
        with Image.open(paths[0]) as loop:
            self.assertEqual(loop.n_frames, 12)
        self.assertTrue(paths[1].read_bytes().startswith(b"PK"))
        with Image.open(paths[2]) as overview:
            self.assertEqual(overview.n_frames, 1)
        with Image.open(paths[3]) as gif:
            self.assertEqual((gif.format, gif.n_frames, gif.info["loop"]), ("GIF", 12, 0))
            self.assertEqual(sum(f.info["duration"] for f in ImageSequence.Iterator(gif)), 1000)

    def test_batch_overview_uses_exif_and_checks_every_source(self):
        source = self.root / "tall.png"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (13, 7), "red").save(source, exif=exif)
        files = {source.name: source}
        checksums = [sha256_file(source)]
        overview = frames_overview(files, checksums=checksums, upright=False)
        self.assertEqual(overview.size, (7 * 8 + 4, 13 * 8 + 16))
        Image.new("RGB", (13, 7), "green").save(source, exif=exif)
        with self.assertRaisesRegex(ValueError, "changed"):
            frames_overview(files, checksums=checksums, upright=False)


class FramePlayerTests(unittest.IsolatedAsyncioTestCase):
    async def test_report_can_play_a_reference_pair_or_last_to_first_and_restore_the_report(self):
        examples = Path(__file__).resolve().parents[1] / "assets" / "workflows"
        for name, a, b, offset in (("compare", "before", "align", 0), ("sheet", "fit", "fit", -1)):
            with self.subTest(name=name), TemporaryDirectory() as directory:
                root = Path(directory)
                doc = load_workflow_document(examples / f"animation-{name}.json")
                run = execute_workflow(compile_workflow_run(doc, target_node_ids=("compare",), base_dir=examples),
                                       runs_root=root / "runs", progress=SILENT_STATUS)
                async with open_editor(doc, root, size=(112, 33)) as (app, editor, pilot, filename):
                    result = WorkflowResults(doc, "compare", root / "runs")
                    app.push_screen(result)
                    await pilot.pause()
                    await result.workers.wait_for_complete()
                    selector = result.query_one("#result-view-mode", Select)
                    player = result.query_one(FramePlayer)
                    self.assertFalse(player.display)
                    report = result.query_one("#result-output-image", HalfcellImage).image
                    selector.value = "pair"
                    await pilot.pause()
                    for index in (0, 1):
                        if index:
                            await pilot.press("right")
                        await result.workers.wait_for_complete()
                        self.assertTrue(player.display)
                        self.assertEqual(player.index, index)
                        for node, side, expected in ((a, "input", (index + offset) % 12), (b, "output", index)):
                            frames = load_node_result(run.node_manifests[node]).outputs["images"]
                            image = result.query_one(f"#result-{side}-image", HalfcellImage).image
                            self.assertEqual(image.tobytes(), frame_thumbnail(frames, expected, (160, 128)).tobytes())
                    selector.value = "output"
                    await pilot.pause()
                    self.assertFalse(player.display)
                    self.assertIs(result.query_one("#result-output-image", HalfcellImage).image, report)
                    await pilot.press("escape")

    async def test_step_scrub_compare_play_pause_and_export_in_results(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        doc = animation_workflow_template()
        run = execute_workflow(compile_workflow_run(doc, target_node_ids=("fit",), base_dir=root), runs_root=root / "runs",
                               progress=SILENT_STATUS)
        async with open_editor(doc, root, size=(106, 34)) as (app, editor, pilot, filename):
            result = WorkflowResults(doc, "fit", root / "runs")
            app.push_screen(result)
            await pilot.pause()
            await result.workers.wait_for_complete()
            player = result.query_one(FramePlayer)
            self.assertTrue(player.display)
            self.assertFalse(player.playing)
            await pilot.press("left")
            await pilot.pause()
            self.assertEqual(player.index, 11)
            result.query_one("#result-view-mode", Select).value = "compare"
            await pilot.pause()
            await result.workers.wait_for_complete()
            for node, side in (("split", "input"), ("fit", "output")):
                frames = load_node_result(run.node_manifests[node]).outputs["images"]
                image = result.query_one(f"#result-{side}-image", HalfcellImage).image
                self.assertEqual(image.tobytes(), frame_thumbnail(frames, 11, (160, 128)).tobytes())
            await pilot.resize_terminal(80, 24)
            await pilot.pause()
            self.assertEqual(player.index, 11)
            await pilot.press("right")
            await pilot.pause()
            self.assertEqual(player.index, 0)
            bar = player.query_one(FrameScrubber)
            await pilot.click(bar, offset=(bar.content_size.width - 1, 0))
            await pilot.pause()
            self.assertEqual(player.index, 11)
            await pilot.click("#frame-speed")
            await pilot.pause()
            self.assertEqual(str(player.query_one("#frame-speed", Button).label), "0.5×")
            await pilot.press("space")
            await pilot.pause(0.35)
            self.assertTrue(player.playing)
            self.assertNotEqual(player.index, 11)
            await pilot.click("#result-info")
            await pilot.pause()
            self.assertFalse(player.playing)
            await pilot.click("#result-info")
            await pilot.pause()
            await pilot.click("#result-export")
            dest = root / "preview.apng"
            app.screen.query_one(Input).value = str(dest)
            await pilot.press("enter")
            await pilot.pause()
            await result.workers.wait_for_complete()
            with Image.open(dest) as image:
                self.assertEqual(image.n_frames, 12)
                self.assertAlmostEqual(image.info["duration"], 1000 / 12)
            await pilot.press("escape")
