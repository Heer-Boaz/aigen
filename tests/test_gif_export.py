from fractions import Fraction
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageSequence

from aigen.gif_export import export_gif
from aigen.manifest_io import sha256_file
from aigen.media_timing import FrameTimeline, probe_video
from aigen.progress import SILENT_STATUS
from aigen.workflow_artifacts import ImageSequenceArtifact
from aigen.workflow_compilation import compile_workflow_run
from aigen.workflow_document_io import load_workflow_document
from aigen.workflow_execution import execute_workflow
from aigen.workflow_media_results import export_media
from aigen.workflow_script import Flow


class GifExportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.dest = self.root / "loop.gif"

    def save(self, name, image):
        path = self.root / f"{name}.png"
        image.save(path)
        return path

    def frames(self, files, holds, fps=60):
        return ImageSequenceArtifact(
            identity="frames", paths=tuple(map(str, files)), frame_sha256s=tuple(map(sha256_file, files)),
            timeline=FrameTimeline(time_base=Fraction(1, fps), pts=(0, *accumulate(holds[:-1])), durations=holds),
        )

    def test_transparent_gif_retains_palette_duplicates_and_absolute_timing(self):
        image = Image.new("RGBA", (256, 1))
        for i in range(255):
            image.putpixel((i, 0), (i, 0, 0, 255))
        a = self.save("a", image)
        b = self.save("b", Image.new("RGBA", image.size))
        indexed = Image.new("P", image.size, 0)
        indexed.putpalette([0, 0, 0, 7, 42, 13])
        indexed.info["transparency"] = 0
        indexed.putpixel((255, 0), 1)
        c = self.save("c", indexed)
        track = self.frames((a, a, b, c), (5, 5, 5, 3))
        export_media(track, self.dest)
        with Image.open(self.dest) as gif:
            self.assertEqual((gif.info["loop"], gif.n_frames), (0, 4))
            for frame, path, ms in zip(ImageSequence.Iterator(gif), track.paths, (80, 90, 80, 50), strict=True):
                with Image.open(path) as source:
                    self.assertEqual(frame.convert("RGBA").tobytes(), source.convert("RGBA").tobytes())
                self.assertEqual(frame.info["duration"], ms)
        self.assertEqual(probe_video(self.dest).timeline.duration, track.timeline.duration)
        with self.assertRaises(FileExistsError):
            export_media(track, self.dest)

    def test_side_by_side_has_one_floor_a_static_pose_and_two_independent_cycles(self):
        left = self.save("left", Image.new("RGB", (1, 1), "white"))
        a = self.save("a", Image.new("RGB", (2, 2), "red"))
        b = self.save("b", Image.new("RGB", (2, 2), "blue"))
        still = self.frames((left,), (600,))
        short = self.frames((a, b), (3, 3))
        long = self.frames((b, a), (4, 8))
        export_gif((still, short, long), self.dest, scale=2, background="#345678", plays=3)
        with Image.open(self.dest) as gif:
            self.assertEqual((gif.size, gif.info["loop"]), ((10, 4), 2))
            red, blue = (255, 0, 0), (0, 0, 255)
            samples = [(50, red, blue), (20, blue, blue), (30, blue, red), (50, red, red), (50, blue, red)]
            for frame, (duration, middle, right) in zip(ImageSequence.Iterator(gif), samples, strict=True):
                self.assertEqual(frame.info["duration"], duration)
                rgb = frame.convert("RGB")
                self.assertEqual(rgb.getpixel((1, 1)), (52, 86, 120))
                self.assertEqual(rgb.getpixel((1, 2)), (255, 255, 255))
                self.assertEqual(rgb.getpixel((2, 3)), middle)
                self.assertEqual(rgb.getpixel((6, 0)), right)

    def test_short_holds_preserve_clip_length_and_use_browser_safe_delays(self):
        a = self.save("a", Image.new("RGBA", (3, 1), (255, 255, 0, 127)))
        b = self.save("b", Image.new("RGBA", (3, 1), (255, 255, 0, 128)))
        track = self.frames((a, b) * 30, (1,) * 60)
        export_gif((track,), self.dest, plays=1)
        with Image.open(self.dest) as gif:
            self.assertNotIn("loop", gif.info)
            self.assertEqual(gif.convert("RGBA").getpixel((0, 0))[3], 0)
            gif.seek(1)
            self.assertEqual(gif.convert("RGBA").getpixel((0, 0)), (255, 255, 0, 255))
        timeline = probe_video(self.dest).timeline
        self.assertEqual(timeline.duration, 1)
        self.assertGreaterEqual(min(timeline.durations) * timeline.time_base, Fraction(2, 100))

    def test_bad_exports_leave_the_existing_file_alone(self):
        a = self.save("a", Image.new("RGB", (3, 1)))
        b = self.save("b", Image.new("RGB", (3, 1)))
        track = self.frames((a, b), (1, 4))
        self.dest.write_bytes(b"keep")
        for key in ("timeline", "frame_sha256s"):
            with self.assertRaises(ValueError):
                export_media(track.model_copy(update={key: None}), self.root / "bad.gif")
        self.save("b", Image.new("RGB", (4, 1)))
        with self.assertRaisesRegex(ValueError, "changed"):
            export_gif((track,), self.dest, replace=True)
        with self.assertRaisesRegex(ValueError, "Fit frames"):
            export_gif((self.frames((a, b), (1, 4)),), self.dest, replace=True)
        self.assertEqual(self.dest.read_bytes(), b"keep")
        self.assertFalse(list(self.root.glob(".aigen-export-*")))

    def test_output_node_reserves_filenames_and_exports_again_on_a_warm_cache(self):
        a = self.save("a", Image.new("RGB", (3, 2), "red"))
        b = self.save("b", Image.new("RGB", (3, 2), "blue"))
        flow = Flow("GIF output")
        first = flow.add("image-source", path=str(a))
        second = flow.add("image-source", path=str(b))
        still = flow.add("images-to-frames", images=first)
        motion = flow.add("images-to-frames", images=[first, second], fps=5)
        flow.add("export-gif", "gif", images=[motion, still], path="out", filename="move", scale=2)
        flow.save(self.root / "workflow.json")
        document = load_workflow_document(self.root / "workflow.json")
        plan = compile_workflow_run(document, base_dir=self.root)
        dest = self.root / "out/move.gif"
        for _ in range(2):
            run = execute_workflow(plan, runs_root=self.root / "runs", progress=SILENT_STATUS)
            video = run.terminal_outputs["gif"]["video"]
            self.assertEqual((video.path, video.content_sha256), (str(dest), sha256_file(dest)))
            self.assertEqual((video.info.width, video.info.height, video.info.frames), (12, 4, 2))
            with self.assertRaisesRegex(ValueError, "already exists"):
                compile_workflow_run(document, base_dir=self.root)
            dest.unlink()
        flow.add("export-gif", "second", images=motion, path="out", filename="move.gif", replace=True)
        with self.assertRaisesRegex(ValueError, "Duplicate export"):
            compile_workflow_run(flow.document, base_dir=self.root)
