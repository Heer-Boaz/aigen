"""Describe every animation of a figure or an effect in a TOML file, and make its game pictures from sheets and videos.

    aigen workflow run --input hero.toml

The file holds the facts about the figure, such as how large it is drawn on each sheet and where its hat goes.
This module turns them into an ordinary workflow. docs/animation.md explains the settings.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import tomllib
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from aigen.frame_finishing import numbered_lines, parse_picks, parse_placements, parse_turns
from aigen.workflow_graph import WorkflowModel
from aigen.workflow_script import Flow, Step


# What stays in the middle of the picture. On a floor: the feet, the head, the middle of the cell on the sheet, or that
# of the body. A sheet that is cut around each pose has no cells, and a walk keeps its head there while the feet go by.
# A video whose figure stays in its place moves up and down by itself, over one floor for all pictures.
# What flies or glows has no floor and keeps the middle of its cell.
ANCHORS = {
    "feet": {"anchor": "base"},
    "head": {"anchor": "top", "floor": "each"},
    "cell": {"anchor": "canvas", "floor": "each"},
    "body": {"anchor": "centroid", "floor": "each"},
    "place": {"anchor": "canvas", "floor": "all"},
    "middle": {"anchor": "canvas"},
}


class Drawing(WorkflowModel):
    """What is behind a drawing, and which pixels count as drawn."""

    background: Literal["transparent", "flat", "scene"] = "transparent"
    tolerance: int = Field(default=0, ge=0, le=255)
    enclosed: bool = False
    grow: int = Field(default=0, ge=-128, le=128)
    threshold: int = Field(default=128, ge=1, le=255)
    min_area: int = Field(default=1, ge=1)


class Picture(Drawing):
    """A picture, or the area of it that is meant."""

    image: str
    area: str = ""


class Reference(Picture):
    """The colors that the figure should have."""

    strength: float = Field(default=0.5, ge=0, le=1)


class Part(Picture):
    """What the figure wears or holds, drawn apart from it."""

    scale: float = Field(gt=0, allow_inf_nan=False)
    origin: tuple[float, float] = (0, 0)


class Animation(Drawing):
    """A sheet or a video. Tables have a line for each picture that needs one, with the number in its file name in front."""

    sheet: str = ""
    video: str = ""
    scale: float = Field(gt=0, allow_inf_nan=False)
    columns: int = Field(default=1, gt=0)
    rows: int = Field(default=1, gt=0)
    areas: str = ""
    auto: bool = False
    frames: str = ""
    first: int = Field(default=1, ge=1)
    mirror: bool = False
    turns: str = ""
    anchor: Literal["feet", "head", "cell", "body", "place", "middle"] = "feet"
    like: str = ""
    measure: int = Field(default=0, ge=0)
    recolor: str = ""
    offsets: str = ""
    pivots: str = ""
    holds: str = "4"
    speed: float = Field(default=0, allow_inf_nan=False)
    parts: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_source(self) -> Animation:
        if bool(self.sheet) == bool(self.video):
            raise ValueError("An animation comes from a sheet or from a video")
        given = self.model_fields_set
        if self.video and (wrong := sorted(given & {"columns", "rows", "areas", "auto", "background", "tolerance", "enclosed"})):
            raise ValueError(f"A video is not a sheet, so it has no {', '.join(wrong)}")
        if (bool(given & {"columns", "rows"}), bool(self.areas), self.auto).count(True) > 1:
            raise ValueError("Cut a sheet by columns and rows, by areas, or auto")
        if self.auto and self.background == "scene":
            raise ValueError("Auto cuts what stands apart on an empty sheet. Use columns and rows, or areas, for a scene")
        return self

    @property
    def pivot(self) -> str:
        return "center" if self.anchor == "middle" else "bottom"


class Variant(WorkflowModel):
    """Pictures of another animation again, without some of the parts."""

    of: str
    frames: str = ""
    without: tuple[str, ...] = ()


class SpriteSet(WorkflowModel):
    output: str
    filename: str = "{animation}_{number}"
    size: float = Field(default=1, gt=0, allow_inf_nan=False)
    max_width: int = Field(default=0, ge=0)
    max_height: int = Field(default=0, ge=0)
    colors: int = Field(default=255, ge=1, le=255)
    bits: int = Field(default=8, ge=1, le=8)
    sharpen: int = Field(default=60, ge=0)
    foot_rows: int = Field(default=14, gt=0)
    head_rows: int = Field(default=40, gt=0)
    fps: int = Field(default=60, gt=0)
    reference: Reference | None = None
    parts: dict[str, Part] = Field(default_factory=dict)
    animations: dict[str, Animation] = Field(min_length=1)
    variants: dict[str, Variant] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_names(self) -> SpriteSet:
        for name, animation in self.animations.items():
            _known(f"{name}.like", [animation.like] if animation.like else [], self.animations)
            _known(f"{name}.parts", animation.parts, self.parts)
            if animation.speed and animation.pivot == "center":
                raise ValueError(f"{name}.speed checks feet on a floor, and with anchor middle there is none")
            if animation.like and self.reference is None:
                raise ValueError(f"{name}.like needs a reference, which has the colors of the figure")
            if animation.like and self.animations[animation.like].like:
                raise ValueError(f"{name}.like must be an animation that follows the reference itself")
        for name, variant in self.variants.items():
            _known(f"{name}.of", [variant.of], self.animations)
            _known(f"{name}.without", variant.without, self.parts)
        both = self.animations.keys() & self.variants.keys()
        if both:
            raise ValueError(f"An animation and a variant have the same name: {', '.join(sorted(both))}")
        return self


def _known(place: str, names: Mapping[str, object] | list[str] | tuple[str, ...], known: Mapping[str, object]) -> None:
    for name in names:
        if name not in known:
            raise ValueError(f"{place} names {name!r}. There are: {', '.join(known) or 'none'}")


def load_sprite_set(path: Path) -> SpriteSet:
    with path.open("rb") as file:
        facts = tomllib.load(file)
    try:
        return SpriteSet.model_validate(facts)
    except ValidationError as error:
        reasons = (": ".join(filter(None, (".".join(map(str, detail["loc"])), detail["msg"].removeprefix("Value error, "))))
                   for detail in error.errors())
        raise ValueError(f"{path.name}: {'; '.join(reasons)}") from error


def sprite_set_flow(path: Path) -> Flow:
    """The workflow that makes the pictures. Its paths count from the directory of the file.

    Everything gets its place at the size of the drawing, and only then becomes smaller around a pivot between
    two pixels. A foot that stands still then falls in the same pixels every time."""
    path = path.expanduser().resolve()
    figure = load_sprite_set(path)
    flow = Flow(path.stem)

    def opened(image: str, drawing: Drawing) -> Step:
        image = flow.add("image-source", path=str(path.parent / image))
        if drawing.background != "flat":
            return image
        return flow.add("remove-background", image=image, tolerance=drawing.tolerance, enclosed=drawing.enclosed)

    def cut_out(images: Step, drawing: Drawing) -> Step:
        return flow.add("cut-out-frames", images=images, grow=drawing.grow, min_area=drawing.min_area)

    def picture(source: Picture) -> Step:
        image = opened(source.image, source)
        if source.area:
            image = flow.add("split-sprite-sheet", image=image, mode="areas", areas=" ".join(source.area.split()),
                             threshold=source.threshold, min_area=source.min_area)
        elif source.background == "scene":
            image = flow.add("images-to-frames", images=image)
        return cut_out(image, source) if source.background == "scene" else image

    def pictures_of(name: str, animation: Animation) -> Step:
        """All that a sheet or a video has, to choose from."""
        if animation.video:
            return flow.add("extract-video-frames", name, video=flow.add("video-source", path=str(path.parent / animation.video)))
        if animation.areas:
            layout = {"mode": "areas", "areas": animation.areas}
        elif animation.auto:
            layout = {"mode": "auto"}
        elif animation.background == "scene":
            layout = {"mode": "grid", "columns": animation.columns, "rows": animation.rows}
        else:
            layout = {"mode": "components", "columns": animation.columns, "rows": animation.rows, "room": 0.25}
        return flow.add("split-sprite-sheet", name, image=opened(animation.sheet, animation),
                        threshold=animation.threshold, min_area=animation.min_area, **layout)

    reference = figure.reference and picture(figure.reference)
    loose = {name: picture(part) for name, part in figure.parts.items()}
    frames, samples = {}, {}
    # The colors of one animation can depend on those of another.
    for name, animation in sorted(figure.animations.items(), key=lambda item: bool(item[1].like)):
        cells = pictures_of(f"{name}-source", animation)
        if animation.frames:
            cells = flow.add("pick-frames", images=cells, frames=animation.frames)
        if animation.video or animation.background == "scene":
            cells = cut_out(cells, animation)
        if animation.recolor:
            cells = flow.add("match-frame-colors", images=cells, reference=flow.add("pick-frames", images=cells, frames="1"),
                             strength=1, measure=0, frames=_picks(name, animation, animation.recolor))
        if animation.mirror:
            cells = flow.add("scale-frames", images=cells, factor=1, sharpen=0, mirror=True)
        if animation.turns:
            cells = flow.add("turn-frames", images=cells, turns=_turns(name, animation))
        if reference:
            # Measured at the size of the game, as what it is compared with.
            shown = flow.add("pick-frames", images=cells, frames=str((animation.measure or animation.first) - animation.first + 1))
            samples[name] = shown = flow.add("scale-frames", images=shown, factor=animation.scale * figure.size,
                                             sharpen=figure.sharpen)
            strength = figure.reference.strength
            right = reference if not animation.like else flow.add(
                "match-frame-colors", images=samples[animation.like], reference=reference, strength=strength)
            cells = flow.add("match-frame-colors", images=cells, reference=right, measured=shown, strength=strength)
        rows = figure.head_rows if animation.anchor == "head" else figure.foot_rows
        frames[name] = flow.add("fit-frames", images=cells, width=0, height=0, threshold=128, base_rows=rows,
                                **ANCHORS[animation.anchor])

    def finished(name: str, without: tuple[str, ...] = ()) -> Step:
        animation, images = figure.animations[name], frames[name]
        try:
            for part_name, part in figure.parts.items():
                if part_name in animation.parts and part_name not in without:
                    images = flow.add("overlay-part", images=images, part=loose[part_name], sharpen=0, pivot=animation.pivot,
                                      factor=part.scale / animation.scale, placements=_placements(animation, part, part_name))
            if animation.offsets:
                images = flow.add("nudge-frames", images=images, pivot=animation.pivot,
                                  offsets=_pixels(animation, animation.offsets, 1 / animation.scale))
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        images = flow.add("scale-frames", images=images, factor=animation.scale * figure.size, sharpen=figure.sharpen,
                          keep_pivot=True, pivot=animation.pivot)
        if animation.pivots:
            images = flow.add("nudge-frames", images=images, pivot=animation.pivot,
                              offsets=_pixels(animation, animation.pivots, -1))
        return flow.add("time-frames", images=images, fps=figure.fps, holds=animation.holds)

    pictures = {name: finished(name) for name in figure.animations}
    for name, variant in figure.variants.items():
        images = finished(variant.of, variant.without)
        if variant.frames:
            first = figure.animations[variant.of].first
            images = flow.add("pick-frames", images=images,
                              frames=" ".join(str(number - first + 1) for number in parse_picks(variant.frames)))
        pictures[name] = images
    palette = flow.add("make-palette", "palette", images=list(pictures.values()), colors=figure.colors, bits=figure.bits)
    names = {pivot: {} for pivot in ("bottom", "center")}
    for name, images in pictures.items():
        variant = figure.variants.get(name)
        animation = figure.animations[variant.of if variant else name]
        # On one canvas, to look at and to play. In the game every picture is as small as it can be.
        images = flow.add("trim-frames", images=images, pivot=animation.pivot, together=True)
        images = flow.add("apply-palette", name, images=images, palette=palette)
        first = 1 if variant else animation.first
        names[animation.pivot][name] = images, first
        trimmed = flow.add("trim-frames", images=images, pivot=animation.pivot)
        flow.add("export-frames", f"{name}-export", images=trimmed, path=str(path.parent / figure.output), replace=True,
                 filename=figure.filename.replace("{animation}", name).replace("{pivot}", animation.pivot), first=first,
                 max_width=figure.max_width, max_height=figure.max_height)
        if animation.speed and not variant:
            flow.add("check-footing", f"{name}-footing", images=images, speed=animation.speed, fps=figure.fps)
    for pivot, shown in names.items():
        if shown:
            flow.add("compare-animations", "overview" if pivot == "bottom" or not names["bottom"] else "overview-middle",
                     images=[images for images, _ in shown.values()], pivot=pivot,
                     names="\n".join(f"{name} {first}" for name, (_, first) in shown.items()))
    return flow


def _turns(name: str, animation: Animation) -> str:
    try:
        return "\n".join(f"{_number(animation, number)} {angle:g}" for number, angle in parse_turns(animation.turns).items())
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error


def _picks(name: str, animation: Animation, text: str) -> str:
    try:
        return " ".join(str(_number(animation, number)) for number in parse_picks(text))
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error


def _number(animation: Animation, number: int) -> int:
    if number < animation.first:
        raise ValueError(f"There is no picture {number}: they count from {animation.first}")
    return number - animation.first + 1


def _pixels(animation: Animation, text: str, factor: float) -> str:
    lines = []
    for number, values in numbered_lines(text).items():
        try:
            x, y = map(float, values)
        except ValueError:
            raise ValueError(f"Picture {number} needs two numbers: x y") from None
        lines.append(f"{_number(animation, number)} {round(x * factor)} {round(y * factor)}")
    return "\n".join(lines)


def _placements(animation: Animation, part: Part, name: str) -> str:
    """The places of a part on the sheet, from those on the figure."""
    pixel = 1 / animation.scale
    lines = []
    for number, place in parse_placements(animation.parts[name]).items():
        words = [f"{_number(animation, number)} {place.x * pixel:g} {place.y * pixel:g} {place.angle:g}"]
        if place.behind:
            words.append("behind")
        if place.mirror:
            words.append("mirror")
        if place.at:
            words.append("at " + " ".join(f"{start + at / part.scale:g}" for start, at in zip(part.origin, place.at)))
        words += ("over " + " ".join(f"{value * pixel:g}" for value in area) for area in place.over)
        lines.append(" ".join(words))
    return "\n".join(lines)
