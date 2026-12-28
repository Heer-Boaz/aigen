"""Lay out whole sprite canvases on a screen, or screens in a grid."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from math import isfinite

from PIL import Image, ImageDraw, ImageFont

from aigen.image_dimensions import size_within_bounds
from aigen.workflow_graph import AnimationGridConfig, SpriteLineupConfig


Size = tuple[int, int]
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class AnimationLayout:
    background: Image.Image
    boxes: list[Box]
    report: dict
    # Independent grid cells can be replaced in place. A lineup can have overlapping layers.
    cell_fill: str | None = None


def animation_grid(sizes: Sequence[Size], config: AnimationGridConfig) -> AnimationLayout:
    columns = min(config.columns, len(sizes))
    widths = [max(w for w, _ in sizes[i::columns]) for i in range(columns)]
    heights = [max(h for _, h in sizes[i:i + columns]) for i in range(0, len(sizes), columns)]
    gap = config.spacing
    xs = list(accumulate((w + gap for w in widths), initial=0))
    ys = list(accumulate((h + gap for h in heights), initial=0))
    size = xs[-1] - gap, ys[-1] - gap
    canvas = (Image.new("RGBA", size) if config.background == "transparent"
              else Image.new("RGB", size, config.background))
    boxes = []
    for i, (w, h) in enumerate(sizes):
        row, col = divmod(i, columns)
        x = xs[col] + (widths[col] - w) // 2
        bottom = ys[row + 1] - gap
        boxes.append((x, bottom - h, x + w, bottom))
    return AnimationLayout(canvas, boxes, {"columns": columns, "rows": len(heights), "boxes": boxes}, config.background)


def _game_sizes(sizes: Sequence[Size], config: SpriteLineupConfig, lengths: list[str]) -> list[Size]:
    reference = config.reference_height or sizes[0][1]
    if not lengths:
        scale = reference / sizes[0][1]
        return [(max(1, round(w * scale)), max(1, round(h * scale))) for w, h in sizes]
    try:
        values = list(map(float, lengths))
    except ValueError:
        raise ValueError("Heights needs numbers in one unit, separated by spaces") from None
    if len(values) != len(sizes) or any(not isfinite(s) or s <= 0 for s in values):
        raise ValueError(f"Heights needs one positive length per input ({len(sizes)})")
    result = []
    for (w, h), length in zip(sizes, values):
        height = max(1, round(reference * length / values[0]))
        result.append(size_within_bounds(w, h, 0, height))
    return result


def sprite_lineup(sizes: Sequence[Size], config: SpriteLineupConfig) -> AnimationLayout:
    w, h = config.display_width or config.width, config.display_height or config.height
    visible = config.crop_height or h
    floor = config.baseline or round(visible * 0.8)
    if not 0 < floor <= visible <= h:
        raise ValueError("Baseline must fit the visible screen and crop height must fit the display")
    if 2 * config.inset >= w:
        raise ValueError("The two side insets must leave room for the sprites")
    names = [name.strip() for name in config.names.splitlines() if name.strip()]
    if names and len(names) != len(sizes):
        raise ValueError(f"Names needs one line per input ({len(sizes)})")
    lengths = config.heights.replace(",", " ").split()
    game = _game_sizes(sizes, config, lengths)
    measures = [f"{s} {config.unit}" for s in lengths] if config.unit else []
    boxes = []
    span = w - 2 * config.inset
    for i, (width, height) in enumerate(game):
        # Round once per axis, about the pivot. Never fit a pose to its visible ink.
        dw, dh = max(1, round(width * w / config.width)), max(1, round(height * h / config.height))
        center = config.inset + (2 * i + 1) * span // (2 * len(game))
        x = center - dw // 2
        boxes.append((x, floor - dh, x + dw, floor))

    canvas = Image.new("RGB", (w, visible), "#b3c3d6")
    draw = ImageDraw.Draw(canvas)
    if floor < visible:
        draw.rectangle((0, floor, w - 1, visible - 1), fill="#9badc5")
        draw.line((0, floor, w - 1, floor), fill="#7d93ae", width=max(1, round(h / 240)))
    if config.caption or config.guides or names or measures:
        _annotate(draw, boxes, game, names, measures, config, w, visible)
    return AnimationLayout(canvas, boxes, {
        "raster": (config.width, config.height), "display": (w, h), "baseline": floor,
        "sprites": [{"name": names[i] if names else "", "size": size, "box": box,
                     "length": lengths[i] if lengths else "", "unit": config.unit,
                     "screen_fraction": size[1] / config.height} for i, (size, box) in enumerate(zip(game, boxes))],
    })


def _annotate(draw: ImageDraw.ImageDraw, boxes: list[Box], game: list[Size], names: list[str],
              measures: list[str], config: SpriteLineupConfig, w: int, visible: int) -> None:
    ink = "#1d2b42"
    text = max(10, min(20, round(w / 32)))
    font = ImageFont.load_default(size=text)
    small = ImageFont.load_default(size=max(9, round(text * .85)))
    header = round(text * 2.2) if config.caption else 0
    if config.caption:
        height = game[0][1]
        info = f"{height} px   ·   {height / config.height:.1%}"
        if font.getlength(config.caption) + small.getlength(info) + 3 * text > w:
            raise ValueError("Caption is too long for the display width")
        draw.rectangle((0, 0, w - 1, header - 1), fill=ink)
        draw.text((text, header // 2), config.caption, font=font, anchor="lm", fill="#f5f8ff")
        draw.text((w - text, header // 2), info, font=small, anchor="rm", fill="#99e2eb")
    if config.guides:
        y = boxes[0][1]
        for x in range(0, w, 9):
            draw.line((x, y, x + 4, y), fill="#7d93ae")
    labels = [(rows, face) for rows, face in ((names, font), (measures, small)) if rows]
    for i, (left, top, right, bottom) in enumerate(boxes):
        x = (left + right) // 2
        if top < header + (text + 4 if config.guides else 0):
            raise ValueError(f"Input {i + 1} needs more room above the baseline")
        if config.guides:
            draw.text((x, top - text // 2 - 4), f"{game[i][1]} px", font=small, anchor="mm", fill=ink)
        for line, (rows, face) in enumerate(labels):
            if bottom + text * len(labels) > visible or face.getlength(rows[i]) > (w - 2 * config.inset) / len(game):
                raise ValueError(f"Label {i + 1} needs more room below the sprites or a wider display")
            y = bottom + (line + 1) * (visible - bottom) // (len(labels) + 1)
            draw.text((x, y), rows[i], font=face, anchor="mm", fill=ink)
