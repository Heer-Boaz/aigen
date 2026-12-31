"""Run the workflow nodes that finish animation frames for a game."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from pathlib import Path

from PIL import Image

from aigen.artifact_actions import export_artifact
from aigen.frame_finishing import (
    FramePalette, make_palette, match_frame_colors, overlay_part, palette_colors, parse_boxes, parse_factors, parse_holds, parse_offsets,
    parse_picks, parse_placements, parse_turns, part_corner, room_for, shift_frame, trim_frame, trim_reach,
    turn_frame, turn_reach, turned_part,
)
from aigen.frame_refinement import refine_frame, transfer_details
from aigen.frame_resampling import FrameSampler
from aigen.frame_selection import variant_settings
from aigen.image_io import frame_size, load_rgba, open_image
from aigen.media_timing import FrameTimeline
from aigen.sprite_sheets import parse_areas, parse_rectangle
from aigen.workflow_artifacts import ImageSequenceArtifact, WorkflowArtifact, image_paths, one_artifact, picture_path
from aigen.workflow_batch import export_directory
from aigen.workflow_cache import GeneratedNodeOutput
from aigen.workflow_graph import (
    ApplyPaletteNode, ArtifactType, CutOutFramesNode, ExportFramesConfig, MakePaletteNode, MatchFrameColorsNode, RefineFramesNode,
    NudgeFramesNode, OverlayPartNode, PickFramesNode, ScaleFramesNode, SelectVariantsNode, SplitSpriteSheetNode,
    TimeFramesNode, TransferDetailsNode, TrimFramesNode, TurnFramesNode, WorkflowConnection, WorkflowNode,
)


FRAME_FINISHING_NODES = (
    ScaleFramesNode, TurnFramesNode, NudgeFramesNode, MatchFrameColorsNode, RefineFramesNode, MakePaletteNode,
    ApplyPaletteNode, SelectVariantsNode, TransferDetailsNode, OverlayPartNode, TrimFramesNode, PickFramesNode, TimeFramesNode,
)


@dataclass(frozen=True)
class CompiledFrameExport:
    directory: Path
    filename: str
    first: int
    replace: bool
    max_width: int
    max_height: int


def plan_frame_export(config: ExportFramesConfig, base: Path) -> CompiledFrameExport:
    directory = export_directory(config.path, base, "Export frames")
    if "{number}" not in config.filename or "/" in config.filename or "\\" in config.filename:
        raise ValueError(f"Export filename needs {{number}} and no directory: {config.filename!r}")
    return CompiledFrameExport(
        directory, config.filename, config.first, config.replace,
        config.max_width, config.max_height,
    )


def export_frames(config: CompiledFrameExport, images: ImageSequenceArtifact) -> None:
    """Write each frame under its number.

    Nothing is written when a frame is too large, or when a file exists that may not be replaced."""
    destinations = [
        config.directory / (config.filename.replace("{number}", str(number)) + Path(path).suffix)
        for number, path in enumerate(images.paths, config.first)
    ]
    for path, destination in zip(images.paths, destinations, strict=True):
        width, height = frame_size(path)
        if 0 < config.max_width < width or 0 < config.max_height < height:
            raise ValueError(f"{destination.name} is {width} by {height} pixels, larger than "
                             f"{config.max_width or 'any width'} by {config.max_height or 'any height'}")
    existing = next((path for path in destinations if path.exists() or path.is_symlink()), None)
    if existing is not None and not config.replace:
        raise ValueError(f"Output already exists: {existing}")
    checksums = images.frame_sha256s or (None,) * len(destinations)
    for path, destination, checksum in zip(images.paths, destinations, checksums, strict=True):
        export_artifact(Path(path), destination, expected_sha256=checksum, replace=config.replace)


def check_frame_table(node: WorkflowNode, inputs: Mapping[str, Sequence[WorkflowConnection]]) -> None:
    if isinstance(node, SelectVariantsNode):
        variant_settings(node.config, len(inputs["variants"]))
    elif isinstance(node, ScaleFramesNode):
        parse_factors(node.config.factors)
        if node.config.grid != "fixed":
            parse_rectangle(node.config.focus, "Focus")
    elif isinstance(node, CutOutFramesNode):
        parse_boxes(node.config.solid)
        parse_rectangle(node.config.shadow, "Shadow")
    elif isinstance(node, RefineFramesNode) and node.config.mix and "guide" not in inputs:
        raise ValueError(f"{node.id} needs a guide sequence for Mix")
    elif isinstance(node, NudgeFramesNode):
        parse_offsets(node.config.offsets)
    elif isinstance(node, TurnFramesNode):
        parse_turns(node.config.turns)
    elif isinstance(node, OverlayPartNode):
        parse_placements(node.config.placements)
    elif isinstance(node, PickFramesNode) or isinstance(node, MatchFrameColorsNode) and node.config.frames:
        parse_picks(node.config.frames)
    elif isinstance(node, TimeFramesNode):
        parse_holds(node.config.holds)
    elif isinstance(node, SplitSpriteSheetNode) and node.config.mode == "areas":
        parse_areas(node.config.areas)


def _arranged(images: ImageSequenceArtifact, numbers: Sequence[int], tick: Fraction,
              durations: tuple[int, ...]) -> dict[str, GeneratedNodeOutput]:
    timeline = FrameTimeline(time_base=tick, durations=durations, pts=(0, *accumulate(durations[:-1])))
    paths = tuple(Path(images.paths[number - 1]) for number in numbers)
    return {"images": GeneratedNodeOutput(ArtifactType.IMAGE_SEQUENCE, paths, timeline=timeline)}


def _room(figures: Iterable[tuple[tuple[int, int], Image.Image, tuple[int, int]]], pivot: str) -> tuple[int, int, int]:
    """Every frame grows as much as the one that needs it most."""
    side = above = below = 0
    for size, figure, corner in figures:
        wider, higher, lower = room_for(size, figure, *corner, pivot)
        side, above, below = max(side, wider), max(above, higher), max(below, lower)
    return side, above, below


def _load_as_is(path: str) -> Image.Image:
    with open_image(Path(path)) as image:
        return image.copy() if image.mode == "P" else image.convert("RGBA")


def finish_frames(
    node: WorkflowNode, inputs: Mapping[str, Sequence[WorkflowArtifact]], staging: Path,
) -> dict[str, GeneratedNodeOutput]:
    if isinstance(node, MakePaletteNode):
        pixels = (load_rgba(path) for artifact in inputs["images"] for path in image_paths(artifact))
        output = staging / "palette.png"
        make_palette(pixels, node.config.colors, node.config.bits).save(output)
        return {"image": GeneratedNodeOutput(ArtifactType.IMAGE, (output,))}

    images = one_artifact(inputs, "images", ImageSequenceArtifact)
    count = len(images.paths)
    if isinstance(node, SelectVariantsNode):
        from aigen.frame_variants import select_variants
        paths, report = select_variants(images.paths, [image_paths(take) for take in inputs["variants"]], node.config)
        return {"images": GeneratedNodeOutput(ArtifactType.IMAGE_SEQUENCE, paths, report=report)}
    if isinstance(node, TimeFramesNode):
        return _arranged(images, tuple(range(1, count + 1)) * node.config.repeat, Fraction(1, node.config.fps),
                         parse_holds(node.config.holds, count) * node.config.repeat)
    if isinstance(node, PickFramesNode):
        picks = parse_picks(node.config.frames, count)
        if images.timeline is None:
            paths = tuple(Path(images.paths[number - 1]) for number in picks)
            return {"images": GeneratedNodeOutput(ArtifactType.IMAGE_SEQUENCE, paths)}
        return _arranged(images, picks, images.timeline.time_base,
                         tuple(images.timeline.durations[number - 1] for number in picks))

    finish: Callable[[int, Image.Image], Image.Image]
    report = None
    palette = FramePalette(palette_colors(load_rgba(picture_path(inputs["palette"][0], "Palette")))) if inputs.get("palette") else None
    if isinstance(node, ScaleFramesNode):
        config = node.config
        factors = parse_factors(config.factors, count)
        configs = [config.model_copy(update={"factor": factors.get(number, config.factor)}) for number in range(1, count + 1)]
        phases = None
        if config.grid != "fixed":
            from aigen.frame_alignment import align_frames
            phases, report = align_frames((load_rgba(p) for p in images.paths), configs, palette)

        def finish(number, frame):
            sampler = FrameSampler(frame, configs[number - 1])
            scaled = sampler.render(phases[number - 1]) if phases else sampler.render()
            return palette.apply(scaled) if palette else scaled
    elif isinstance(node, TurnFramesNode):
        turns = parse_turns(node.config.turns, count)
        reach = max(turn_reach(load_rgba(path)) for path in images.paths)
        finish = lambda number, frame: turn_frame(frame, turns.get(number, 0), reach)
    elif isinstance(node, NudgeFramesNode):
        offsets = parse_offsets(node.config.offsets, count)
        shifted = ((load_rgba(images.paths[number - 1]), offset) for number, offset in offsets.items())
        room = _room(((frame.size, frame, offset) for frame, offset in shifted), node.config.pivot)
        finish = lambda number, frame: shift_frame(frame, *offsets.get(number, (0, 0)), *room)
    elif isinstance(node, TrimFramesNode):
        pivot = node.config.pivot
        if node.config.together:
            half, rise = zip(*(trim_reach(load_rgba(path), pivot) for path in images.paths))
            shared = max(half), max(rise)
            finish = lambda number, frame: trim_frame(frame, pivot, shared)
        else:
            finish = lambda number, frame: trim_frame(frame, pivot, trim_reach(frame, pivot))
    elif isinstance(node, MatchFrameColorsNode):
        if "measured" in inputs:
            measured = load_rgba(picture_path(inputs["measured"][0], "Measured"))
        elif node.config.measure > count:
            raise ValueError(f"There is no frame {node.config.measure} to measure, there are {count} frames")
        else:
            measured = load_rgba(images.paths[node.config.measure - 1]) if node.config.measure else None
        references = image_paths(inputs["reference"][0])
        if len(references) > 1 and (measured is not None or len(references) != count):
            raise ValueError(f"Use one reference or {count} matching references with Measure 0 and no measured picture")
        reference = load_rgba(references[0]) if len(references) == 1 else None
        table = None if measured is None else match_frame_colors(measured, reference, node.config.strength)
        chosen = parse_picks(node.config.frames, count) if node.config.frames else range(1, count + 1)

        def finish(number, frame):
            if number not in chosen:
                return frame
            if table is not None:
                return frame.point(table)
            target = reference if reference is not None else load_rgba(references[number - 1])
            return frame.point(match_frame_colors(frame, target, node.config.strength))
    elif isinstance(node, RefineFramesNode):
        guides = [image_paths(item) for item in inputs.get("guide", ())]
        if any(len(paths) != count for paths in guides):
            raise ValueError(f"Each guide needs the same {count} poses as the input")

        def finish(number, frame):
            return refine_frame(frame, [load_rgba(paths[number - 1]) for paths in guides], node.config)
    elif isinstance(node, TransferDetailsNode):
        donors = one_artifact(inputs, "details", ImageSequenceArtifact).paths
        references = one_artifact(inputs, "reference", ImageSequenceArtifact).paths
        if not len(donors) == len(references) == count:
            raise ValueError(f"Details and reference each need the same {count} poses as the input")
        changes = []
        report = {"pixels_transferred": changes}

        def finish(number, frame):
            output, changed = transfer_details(frame, _load_as_is(donors[number - 1]),
                                                load_rgba(references[number - 1]), node.config)
            changes.append(changed)
            return output
    elif isinstance(node, ApplyPaletteNode):
        finish = lambda number, frame: palette.apply(frame, node.config.despeckle)
    elif isinstance(node, OverlayPartNode):
        placements = parse_placements(node.config.placements, count)
        part = load_rgba(picture_path(inputs["part"][0], "Part"))
        rotations = {}
        parts = {}
        for number, place in placements.items():
            transform = place.angle, place.mirror, place.at
            if transform not in rotations:
                rotations[transform] = turned_part(part, place, node.config.factor, node.config.sharpen)
            parts[number] = rotations[transform]
        sizes = ((number, frame_size(images.paths[number - 1])) for number in placements)
        pivot = node.config.pivot
        room = _room(((size, parts[n], part_corner(size, parts[n], placements[n], pivot)) for n, size in sizes), pivot)
        finish = lambda number, frame: (
            overlay_part(frame, parts[number], placements[number], room, pivot)
            if number in placements else shift_frame(frame, 0, 0, *room)
        )
    else:
        raise TypeError(f"not a frame finishing node: {node.kind}")

    outputs = []
    load = _load_as_is if isinstance(node, (TrimFramesNode, TransferDetailsNode)) else load_rgba
    for number, path in enumerate(images.paths, 1):
        output = staging / f"frame-{number}.png"
        try:
            finish(number, load(path)).save(output)
        except ValueError as error:
            raise ValueError(f"Frame {number}: {error}") from error
        outputs.append(output)
    return {"images": GeneratedNodeOutput(ArtifactType.IMAGE_SEQUENCE, tuple(outputs), report=report)}
