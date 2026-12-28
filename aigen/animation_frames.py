"""Fit an animation in one coordinate system so pose changes retain their scale."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from aigen.generation.image_transforms import apply_alpha_threshold
from aigen.image_dimensions import size_within_bounds
from aigen.image_io import image_alpha, open_image, oriented_image_size
from aigen.workflow_graph import FitFramesConfig


@dataclass(frozen=True)
class AlphaBounds:
    box: tuple[int, int, int, int]
    base: tuple[int, int]
    centroid: tuple[int, int] | None = None


def top_middle(mask: np.ndarray, rows: int) -> int:
    """The horizontal center of the highest rows, by all their pixels. A lock of hair then hardly moves a head."""
    top = int(mask.any(axis=1).argmax())
    columns = np.count_nonzero(mask[top:top + rows], axis=0)
    return int((np.arange(columns.size) @ columns + columns.sum() // 2) // columns.sum())


def alpha_bounds(mask: np.ndarray, base_rows: int, *, centroid: bool = False) -> AlphaBounds | None:
    """Half-open pixel bounds and the horizontal span of the lowest occupied band."""
    y = np.count_nonzero(mask, axis=1) if centroid else mask.any(axis=1)
    rows = np.flatnonzero(y)
    if not rows.size:
        return None
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    occupied = mask[top:bottom]
    x = np.count_nonzero(occupied, axis=0) if centroid else occupied.any(axis=0)
    columns = np.flatnonzero(x)
    band = np.flatnonzero(mask[max(top, bottom - base_rows):bottom].any(axis=0))
    center = None
    if centroid:
        # First moments of row/column counts need no full-size coordinate grids.
        n = y.sum()
        center = (int((np.arange(x.size) @ x + n // 2) // n), int((np.arange(y.size) @ y + n // 2) // n))
    return AlphaBounds(
        (int(columns[0]), top, int(columns[-1]) + 1, bottom),
        (int(band[0]), int(band[-1]) + 1),
        center,
    )


@dataclass(frozen=True)
class _Placement:
    box: tuple[int, int, int, int]
    x: int
    y: int


def _placement(path: Path, config: FitFramesConfig) -> _Placement | None:
    if config.anchor == "canvas-bottom" or (config.anchor == "canvas" and config.floor == "none"):
        with Image.open(path) as source:
            w, h = oriented_image_size(source)
        return _Placement((0, 0, w, h), w // 2, h if config.anchor == "canvas-bottom" else h // 2)

    with open_image(path) as source:
        width = source.width
        alpha = image_alpha(source)
        if alpha is None:
            mask = np.ones(source.size[::-1], dtype=bool)
        else:
            mask = np.asarray(alpha) >= config.threshold
        bounds = alpha_bounds(mask, config.base_rows, centroid=config.anchor == "centroid")
    if bounds is None:
        return None
    left, top, right, bottom = bounds.box
    if config.anchor == "canvas":
        return _Placement((0, 0, width, bottom), width // 2, bottom)
    if bounds.centroid is not None:
        x, y = bounds.centroid
        return _Placement(bounds.box, x, y if config.floor == "none" else bottom)
    if config.anchor == "top":
        return _Placement(bounds.box, top_middle(mask, config.base_rows), top if config.floor == "none" else bottom)
    x = sum(bounds.base) // 2 if config.anchor == "base" else (left + right) // 2
    y = (top + bottom) // 2 if config.anchor == "center" and config.floor == "none" else bottom
    return _Placement(bounds.box, x, y)


def fit_frames(paths: Sequence[Path], config: FitFramesConfig) -> Iterator[Image.Image]:
    # Keep only placement data across frames. No decoded sequence in memory.
    placements = [_placement(path, config) for path in paths]
    if config.floor == "all" and config.anchor != "canvas-bottom":
        lowest = max((cell.y for cell in placements if cell is not None), default=0)
        placements = [None if cell is None else replace(cell, y=lowest) for cell in placements]
    left = right = up = down = 0
    for cell in placements:
        if cell is not None:
            x0, y0, x1, y1 = cell.box
            left = max(left, cell.x - x0)
            right = max(right, x1 - cell.x)
            up = max(up, cell.y - y0)
            down = max(down, y1 - cell.y)
    if right + left == 0:
        raise ValueError("No visible frames at this alpha threshold. Lower it or use the canvas anchor")

    # Integer pivots avoid a half-pixel translation when odd and even crops alternate.
    width = max(2 * left, 2 * right - 1)
    bottom = config.floor != "none" or config.anchor in ("bottom", "base", "canvas-bottom")
    height = up if bottom else max(2 * up, 2 * down - 1)
    origin = (width // 2, height if bottom else height // 2)
    padding = config.padding
    target = (width, height)
    if config.resample == "none":
        if (config.width and config.width < width + 2 * padding) or (config.height and config.height < height + 2 * padding):
            raise ValueError(f"Canvas too small for {width} x {height} frames with {padding} px padding and no resampling")
    elif config.width or config.height:
        target = size_within_bounds(width, height, max(0, config.width - 2 * padding),
                                    max(0, config.height - 2 * padding))
    output = (config.width or target[0] + 2 * padding, config.height or target[1] + 2 * padding)
    offset = (output[0] // 2 - target[0] // 2 if config.anchor == "canvas-bottom" else (output[0] - target[0]) // 2,
              output[1] - padding - target[1] if bottom else (output[1] - target[1]) // 2)
    filter_mode = Image.Resampling[config.resample.upper()] if target != (width, height) else None

    for path, cell in zip(paths, placements, strict=True):
        if cell is None:
            yield Image.new("RGBA", output)
            continue
        with open_image(path) as source:
            frame = source if source.mode == "RGBA" else source.convert("RGBA")
            if cell.box != (0, 0, *source.size):
                frame = frame.crop(cell.box)
            if frame.size != (width, height):
                registered = Image.new("RGBA", (width, height))
                registered.paste(frame, (origin[0] + cell.box[0] - cell.x, origin[1] + cell.box[1] - cell.y))
                frame = registered
            # Pillow resizes RGBA through premultiplied RGBa for area and Lanczos filters.
            if filter_mode is not None:
                frame = frame.resize(target, filter_mode)
            if config.hard_alpha:
                frame = apply_alpha_threshold(frame, config.hard_alpha)
            if output != target:
                result = Image.new("RGBA", output)
                result.paste(frame, offset)
            else:
                result = frame.copy() if frame is source else frame
        yield result
