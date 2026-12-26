"""Bridge image and timed frame artifacts without invoking a generation backend."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from pathlib import Path

from PIL import Image

from aigen.animation_frames import fit_frames
from aigen.frame_reports import compare_frames, inspect_frames
from aigen.image_io import open_image
from aigen.media_timing import FrameTimeline
from aigen.progress import StatusReporter
from aigen.sprite_sheets import pack_sprite_sheet, split_sprite_sheet
from aigen.workflow_artifacts import (
    ImageArtifact, ImageBatchArtifact, ImageSequenceArtifact, WorkflowArtifact, one_artifact,
)
from aigen.workflow_cache import GeneratedNodeOutput
from aigen.workflow_graph import (
    AnimationNode, ArtifactType, CompareFramesNode, FitFramesNode, ImagesToFramesNode,
    InspectFramesNode, PackSpriteSheetNode, SplitSpriteSheetNode,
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


def _save_frames(frames: Iterable[Image.Image], directory: Path, *, count: int,
                 progress: StatusReporter, fps: int | None = None) -> dict[str, GeneratedNodeOutput]:
    progress.begin(count, "Prepare animation frames")
    paths = []
    for i, frame in enumerate(frames):
        path = directory / f"frame-{i:06d}.png"
        frame.save(path)
        paths.append(path)
        progress.step(f"Saved frame {i + 1}/{count}")
    timeline = None
    if fps is not None:
        timeline = FrameTimeline(time_base=Fraction(1, fps), pts=tuple(range(count)), durations=(1,) * count)
    return {"images": GeneratedNodeOutput(ArtifactType.IMAGE_SEQUENCE, tuple(paths), timeline=timeline)}


def execute_animation_node(
    node: AnimationNode, inputs: Mapping[str, Sequence[WorkflowArtifact]], staging: Path, *, progress: StatusReporter,
) -> dict[str, GeneratedNodeOutput]:
    if isinstance(node, ImagesToFramesNode):
        items = inputs["images"]
        count = sum(len(item.images) if isinstance(item, ImageBatchArtifact) else 1 for item in items)
        return _save_frames(_images(items), staging, count=count, fps=node.config.fps, progress=progress)
    if isinstance(node, SplitSpriteSheetNode):
        source = one_artifact(inputs, "image", ImageArtifact)
        config = node.config
        with open_image(Path(source.path)) as sheet:
            return _save_frames(split_sprite_sheet(sheet, config), staging, count=config.count or config.columns * config.rows,
                                fps=config.fps, progress=progress)

    sequence = one_artifact(inputs, "images", ImageSequenceArtifact)
    paths = tuple(map(Path, sequence.paths))
    if isinstance(node, FitFramesNode):
        return _save_frames(fit_frames(paths, node.config), staging, count=len(paths), progress=progress)

    progress.phase(node.title)
    report = None
    if isinstance(node, PackSpriteSheetNode):
        result = pack_sprite_sheet(paths, node.config)
    elif isinstance(node, InspectFramesNode):
        result, report = inspect_frames(paths, node.config)
    elif isinstance(node, CompareFramesNode):
        reference = None
        if "reference" in inputs:
            ref = inputs["reference"][0]
            if isinstance(ref, ImageArtifact):
                reference = (Path(ref.path),)
            elif isinstance(ref, ImageSequenceArtifact):
                reference = tuple(map(Path, ref.paths))
            else:
                raise TypeError(f"Unsupported frame reference: {ref.type}")
        result, report = compare_frames(paths, reference, node.config)
    else:
        raise TypeError(f"Unsupported animation node: {node.kind}")
    output = staging / f"{node.kind.value}.png"
    result.save(output)
    return {"image": GeneratedNodeOutput(ArtifactType.IMAGE, (output,), report=report)}
