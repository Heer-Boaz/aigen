"""Describe every animation of one figure in a TOML file, and make its game pictures from the drawn sheets.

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

from aigen.frame_finishing import numbered_lines, parse_picks, parse_placements
from aigen.workflow_graph import WorkflowModel
from aigen.workflow_script import Flow, Step


# What stays in the middle of the picture: the feet, the middle of the cell on the sheet, or that of the body.
ANCHORS = {
    "feet": {"anchor": "base"},
    "cell": {"anchor": "canvas", "floor": True},
    "body": {"anchor": "centroid", "floor": True},
}


class Picture(WorkflowModel):
    """A picture, or the area of it that is meant."""

    image: str
    area: str = ""
    threshold: int = Field(default=128, ge=1, le=255)
    min_area: int = Field(default=1, ge=1)


class Reference(Picture):
    """The colors that the figure should have."""

    strength: float = Field(default=0.5, ge=0, le=1)


class Part(Picture):
    """What the figure wears or holds, drawn apart from it."""

    scale: float = Field(gt=0, allow_inf_nan=False)
    origin: tuple[float, float] = (0, 0)


class Animation(WorkflowModel):
    """A sheet. Tables have a line for each picture that needs one, with the number in its file name in front."""

    sheet: str
    scale: float = Field(gt=0, allow_inf_nan=False)
    columns: int = Field(default=1, gt=0)
    rows: int = Field(default=1, gt=0)
    threshold: int = Field(default=128, ge=1, le=255)
    min_area: int = Field(default=1, ge=1)
    frames: str = ""
    first: int = Field(default=1, ge=1)
    mirror: bool = False
    anchor: Literal["feet", "cell", "body"] = "feet"
    like: str = ""
    measure: int = Field(default=0, ge=0)
    offsets: str = ""
    pivots: str = ""
    parts: dict[str, str] = Field(default_factory=dict)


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
    reference: Reference | None = None
    parts: dict[str, Part] = Field(default_factory=dict)
    animations: dict[str, Animation] = Field(min_length=1)
    variants: dict[str, Variant] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_names(self) -> SpriteSet:
        for name, animation in self.animations.items():
            _known(f"{name}.like", [animation.like] if animation.like else [], self.animations)
            _known(f"{name}.parts", animation.parts, self.parts)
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

    def picture(source: Picture) -> Step:
        image = flow.add("image-source", path=str(path.parent / source.image))
        if not source.area:
            return image
        return flow.add("split-sprite-sheet", image=image, mode="areas", areas=" ".join(source.area.split()),
                        threshold=source.threshold, min_area=source.min_area)

    reference = figure.reference and picture(figure.reference)
    loose = {name: picture(part) for name, part in figure.parts.items()}
    frames, samples = {}, {}
    # The colors of one animation can depend on those of another.
    for name, animation in sorted(figure.animations.items(), key=lambda item: bool(item[1].like)):
        sheet = flow.add("image-source", path=str(path.parent / animation.sheet))
        cells = flow.add("split-sprite-sheet", image=sheet, columns=animation.columns, rows=animation.rows,
                         mode="components", room=0.25, threshold=animation.threshold, min_area=animation.min_area)
        if animation.frames:
            cells = flow.add("pick-frames", images=cells, frames=animation.frames)
        if animation.mirror:
            cells = flow.add("scale-frames", images=cells, factor=1, sharpen=0, mirror=True)
        if reference:
            # Measured at the size of the game, as what it is compared with.
            shown = flow.add("pick-frames", images=cells, frames=str((animation.measure or animation.first) - animation.first + 1))
            samples[name] = shown = flow.add("scale-frames", images=shown, factor=animation.scale * figure.size,
                                             sharpen=figure.sharpen)
            strength = figure.reference.strength
            right = reference if not animation.like else flow.add(
                "match-frame-colors", images=samples[animation.like], reference=reference, strength=strength)
            cells = flow.add("match-frame-colors", images=cells, reference=right, measured=shown, strength=strength)
        frames[name] = flow.add("fit-frames", images=cells, width=0, height=0, threshold=128,
                                base_rows=figure.foot_rows, **ANCHORS[animation.anchor])

    def finished(name: str, without: tuple[str, ...] = ()) -> Step:
        animation, images = figure.animations[name], frames[name]
        try:
            for part_name, part in figure.parts.items():
                if part_name in animation.parts and part_name not in without:
                    images = flow.add("overlay-part", images=images, part=loose[part_name], sharpen=0,
                                      factor=part.scale / animation.scale, placements=_placements(animation, part, part_name))
            if animation.offsets:
                images = flow.add("nudge-frames", images=images,
                                  offsets=_pixels(animation, animation.offsets, 1 / animation.scale))
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error
        images = flow.add("scale-frames", images=images, factor=animation.scale * figure.size, sharpen=figure.sharpen,
                          keep_pivot=True)
        if animation.pivots:
            images = flow.add("nudge-frames", images=images, offsets=_pixels(animation, animation.pivots, -1))
        return images

    pictures = {name: finished(name) for name in figure.animations}
    for name, variant in figure.variants.items():
        images = finished(variant.of, variant.without)
        if variant.frames:
            first = figure.animations[variant.of].first
            images = flow.add("pick-frames", images=images,
                              frames=" ".join(str(number - first + 1) for number in parse_picks(variant.frames)))
        pictures[name] = images
    palette = flow.add("make-palette", "palette", images=list(pictures.values()), colors=figure.colors, bits=figure.bits)
    for name, images in pictures.items():
        images = flow.add("trim-frames", images=images)
        images = flow.add("apply-palette", name, images=images, palette=palette)
        animation = figure.animations.get(name)
        flow.add("export-frames", f"{name}-export", images=images, path=str(path.parent / figure.output), replace=True,
                 filename=figure.filename.replace("{animation}", name), first=animation.first if animation else 1,
                 max_width=figure.max_width, max_height=figure.max_height)
    return flow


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
