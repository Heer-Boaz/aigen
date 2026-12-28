"""Source-over compositing at integer screen coordinates, with optional two-layer measurements."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageColor

from aigen.image_dimensions import Box, intersection
from aigen.image_io import rgba_region
from aigen.sprite_sheets import parse_rectangle
from aigen.workflow_graph import ComposeCanvasConfig


@dataclass(frozen=True)
class CanvasPlan:
    width: int
    height: int
    background: tuple[int, int, int, int]
    layers: tuple[tuple[str, int, int], ...]
    check: tuple[str, str] | None
    region: Box | None
    alpha_min: int


def plan_canvas(config: ComposeCanvasConfig, names: Sequence[str]) -> CanvasPlan:
    """Bind offsets by source, then order once by connection for both rendering and cache identity."""
    positions = config.positions
    for name in names:
        if name not in positions:
            raise ValueError(f"Missing position for layer {name!r}. Set positions.{name} to x y")
    unknown = positions.keys() - names
    if unknown:
        raise ValueError(f"Positions lists unconnected layers: {', '.join(sorted(unknown))}")
    pair = (config.check_left, config.check_right) if config.check_left or config.check_right else None
    if pair and (pair[0] == pair[1] or any(name not in positions for name in pair)):
        raise ValueError("Choose two different connected layers for Check left and Check right, or clear both")
    region = parse_rectangle(config.region, "Region") if pair else None
    if region and (region[2] > config.width or region[3] > config.height):
        raise ValueError(f"Check region {region} extends beyond the {config.width} × {config.height} canvas")
    color = (0, 0, 0, 0) if config.background == "transparent" else ImageColor.getcolor(config.background, "RGBA")
    return CanvasPlan(config.width, config.height, color, tuple((name, *positions[name]) for name in names),
                      pair, region, config.alpha_min)


@dataclass(frozen=True)
class _Mask:
    box: Box
    pixels: np.ndarray

    def crop(self, box: Box) -> np.ndarray:
        x, y = self.box[:2]
        return self.pixels[box[1]-y:box[3]-y, box[0]-x:box[2]-x]


def _measure(left: _Mask | None, right: _Mask | None) -> tuple[int, int | None, int | None]:
    """Intersect the actual masks. Envelopes alone cannot detect holes between disconnected parts."""
    if left is None or right is None:
        return 0, None, None
    top, bottom = max(left.box[1], right.box[1]), min(left.box[3], right.box[3])
    if top >= bottom:
        return 0, None, None
    a = left.pixels[top-left.box[1]:bottom-left.box[1]]
    b = right.pixels[top-right.box[1]:bottom-right.box[1]]
    rows = np.flatnonzero(a.any(axis=1) & b.any(axis=1))
    if not len(rows):
        return 0, None, None
    overlap = intersection(left.box, right.box)
    count = int(np.count_nonzero(left.crop(overlap) & right.crop(overlap))) if overlap else 0
    # rightmost A = A.right - 1 - reverse-index. Distance excludes both endpoints.
    gaps = right.box[0] - left.box[2] + a[:, ::-1].argmax(axis=1)[rows] + b.argmax(axis=1)[rows]
    index = gaps.argmin()
    return count, int(gaps[index]), int(top + rows[index])


def compose_canvas(images: Iterable[Image.Image], plan: CanvasPlan) -> tuple[Image.Image, dict]:
    """Consume one decoded layer at a time. Only the two requested alpha crops survive painting."""
    canvas = Image.new("RGBA", (plan.width, plan.height), plan.background)
    bounds = (0, 0, *canvas.size)
    region = plan.region or bounds
    masks = {}
    layers = []
    for (name, x, y), source in zip(plan.layers, images, strict=True):
        box = intersection(bounds, (x, y, x + source.width, y + source.height))
        layers.append({"name": name, "position": (x, y), "visible_box": box})
        if box is None:
            continue
        left, top, right, bottom = box
        pixels = rgba_region(source, (left - x, top - y, right - x, bottom - y))
        if plan.check and name in plan.check and (area := intersection(box, region)):
            x0, y0, x1, y1 = area
            checked = pixels if area == box else pixels.crop((x0 - left, y0 - top, x1 - left, y1 - top))
            masks[name] = _Mask(area, np.asarray(checked.getchannel("A")) >= plan.alpha_min)
        canvas.alpha_composite(pixels, dest=(left, top))
    report = {"layers": layers}
    if plan.check:
        count, gap, row = _measure(*(masks.get(name) for name in plan.check))
        report["check"] = {
            "layers": plan.check, "region": region, "alpha_min": plan.alpha_min,
            "alpha_overlap_pixels": count, "min_horizontal_gap_px": gap, "gap_y": row,
        }
    return canvas, report
