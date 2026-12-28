"""Bridge image and timed frame artifacts without invoking a generation backend."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from pathlib import Path

from PIL import Image

from aigen.animation_composite import compose_frames
from aigen.animation_frames import fit_frames
from aigen.animation_layout import animation_grid, sprite_lineup
from aigen.background_removal import cut_out_frames
from aigen.animation_reports import check_footing, compare_animations, comparison_grid
from aigen.frame_reports import compare_frames, inspect_frames, inspect_sprite_sheet
from aigen.image_io import frame_size, open_image
from aigen.media_timing import FrameTimeline, merge_timelines
from aigen.progress import StatusReporter
from aigen.sprite_sheets import pack_sprite_sheet, split_sprite_sheet
from aigen.workflow_artifacts import (
    ImageArtifact, ImageBatchArtifact, ImageSequenceArtifact, WorkflowArtifact, image_paths, one_artifact,
)
from aigen.workflow_cache import GeneratedNodeOutput
from aigen.workflow_graph import (
    AnimationNode, ArtifactType, CheckFootingNode, CompareAnimationsNode, CompareFramesNode, CutOutFramesNode, FitFramesNode,
    AnimationGridNode, ComparisonGridNode, ImagesToFramesNode, SpriteLineupNode,
    InspectFramesNode, InspectSpriteSheetNode, PackSpriteSheetNode, SplitSpriteSheetNode,
)


def _images(inputs: Sequence[WorkflowArtifact]) -> Iterator[Image.Image]:
    for artifact in inputs:
        if isinstance(artifact, ImageBatchArtifact):
            items = artifact.images.values()
        elif isinstance(artifact, ImageArtifact):
            items = (artifact,)
        else:
            raise TypeError(f"Expected an image or directory, got {artifact.type}")
        for item in items:
            with open_image(Path(item.path)) as image:
                yield image if image.mode == "RGBA" else image.convert("RGBA")


def _write_frames(frames: Iterable[Image.Image], directory: Path, count: int, progress: StatusReporter) -> tuple[Path, ...]:
    if count:
        progress.begin(count, "Prepare animation frames")
    else:
        progress.phase("Detect animation frames")
    paths = []
    for i, frame in enumerate(frames):
        path = directory / f"frame-{i:06d}.png"
        frame.save(path)
        paths.append(path)
        if count:
            progress.step(f"Saved frame {i + 1}/{count}")
        else:
            progress.phase(f"Saved frame {i + 1}")
    return tuple(paths)


def _save_frames(frames: Iterable[Image.Image], directory: Path, *, count: int,
                 progress: StatusReporter, fps: int | None = None) -> dict[str, GeneratedNodeOutput]:
    paths = _write_frames(frames, directory, count, progress)
    timeline = None
    if fps is not None:
        timeline = FrameTimeline(time_base=Fraction(1, fps), pts=tuple(range(len(paths))), durations=(1,) * len(paths))
    return {"images": GeneratedNodeOutput(ArtifactType.IMAGE_SEQUENCE, paths, timeline=timeline)}


def _combine(node: SpriteLineupNode | AnimationGridNode, items: Sequence[ImageArtifact | ImageSequenceArtifact],
             staging: Path, progress: StatusReporter) -> dict[str, GeneratedNodeOutput]:
    moving = {}
    for lane, item in enumerate(items):
        if isinstance(item, ImageSequenceArtifact) and len(item.paths) > 1:
            if item.timeline is None or len(item.timeline.pts) != len(item.paths):
                raise ValueError(f"Input {lane + 1} needs timing. Connect Time frames before {node.title}")
            moving[lane] = item.timeline
    tracks = [image_paths(item) for item in items]
    sizes = [frame_size(track[0], upright=isinstance(item, ImageSequenceArtifact)) for item, track in zip(items, tracks)]
    layout = (sprite_lineup(sizes, node.config) if isinstance(node, SpriteLineupNode)
              else animation_grid(sizes, node.config))
    rate, end, changes = merge_timelines(moving) if moving else (1, 1, iter(()))
    pts = []
    durations = []

    def frames() -> Iterator[Image.Image]:
        start = 0
        for stop, frame in compose_frames(tracks, sizes, layout, changes, end):
            pts.append(start)
            durations.append(stop - start)
            yield frame
            start = stop

    paths = _write_frames(frames(), staging, 0 if moving else 1, progress)
    timeline = FrameTimeline(time_base=Fraction(1, rate), pts=tuple(pts), durations=tuple(durations))
    return {"images": GeneratedNodeOutput(ArtifactType.IMAGE_SEQUENCE, paths, timeline=timeline, report=layout.report)}


def execute_animation_node(
    node: AnimationNode, inputs: Mapping[str, Sequence[WorkflowArtifact]], staging: Path, *, progress: StatusReporter,
) -> dict[str, GeneratedNodeOutput]:
    if isinstance(node, (SpriteLineupNode, AnimationGridNode)):
        return _combine(node, inputs["images"], staging, progress)
    if isinstance(node, ImagesToFramesNode):
        items = inputs["images"]
        count = sum(len(item.images) if isinstance(item, ImageBatchArtifact) else 1 for item in items)
        return _save_frames(_images(items), staging, count=count, fps=node.config.fps, progress=progress)
    if isinstance(node, (SplitSpriteSheetNode, InspectSpriteSheetNode)):
        source = one_artifact(inputs, "image", ImageArtifact)
        with open_image(Path(source.path)) as sheet:
            if isinstance(node, SplitSpriteSheetNode):
                config = node.config
                count = config.count or (config.columns * config.rows if config.mode in ("grid", "components") else 0)
                return _save_frames(split_sprite_sheet(sheet, config), staging, count=count, fps=config.fps, progress=progress)
            progress.phase(node.title)
            result, report = inspect_sprite_sheet(sheet, node.config)
    elif isinstance(node, ComparisonGridNode):
        progress.phase(node.title)
        cells = [(image_paths(item), isinstance(item, ImageSequenceArtifact)) for item in inputs["images"]]
        result, report = comparison_grid(cells, node.config)
    elif isinstance(node, CompareAnimationsNode):
        progress.phase(node.title)
        result, report = compare_animations([tuple(map(Path, sequence.paths)) for sequence in inputs["images"]], node.config)
    else:
        sequence = one_artifact(inputs, "images", ImageSequenceArtifact)
        paths = tuple(map(Path, sequence.paths))
        if isinstance(node, FitFramesNode):
            return _save_frames(fit_frames(paths, node.config), staging, count=len(paths), progress=progress)
        if isinstance(node, CutOutFramesNode):
            return _save_frames(cut_out_frames(paths, node.config.grow, node.config.min_area), staging, count=len(paths), progress=progress)
        progress.phase(node.title)
        if isinstance(node, CheckFootingNode):
            if sequence.timeline is None:
                raise ValueError("The frames have no timing. Give them their ticks with Time frames")
            result, report = check_footing(paths, sequence.timeline, node.config)
        else:
            result, report = _render_sequence(node, paths, inputs)
    output = staging / f"{node.kind.value}.png"
    result.save(output)
    return {"image": GeneratedNodeOutput(ArtifactType.IMAGE, (output,), report=report)}


def _render_sequence(node: AnimationNode, paths: Sequence[Path], inputs: Mapping[str, Sequence[WorkflowArtifact]]
                     ) -> tuple[Image.Image, dict | None]:
    if isinstance(node, PackSpriteSheetNode):
        return pack_sprite_sheet(paths, node.config), None
    if isinstance(node, InspectFramesNode):
        return inspect_frames(paths, node.config)
    if isinstance(node, CompareFramesNode):
        reference = None
        if "reference" in inputs:
            ref = inputs["reference"][0]
            if isinstance(ref, ImageArtifact):
                reference = (Path(ref.path),)
            elif isinstance(ref, ImageSequenceArtifact):
                reference = tuple(map(Path, ref.paths))
            else:
                raise TypeError(f"Unsupported frame reference: {ref.type}")
        return compare_frames(paths, reference, node.config)
    raise TypeError(f"Unsupported animation node: {node.kind}")
