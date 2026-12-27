"""Judge whole animations: feet that should stand still on the floor, and animations beside each other."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from aigen.frame_finishing import pivot_point
from aigen.image_io import frame_size, open_image, resampling_pixels
from aigen.media_timing import FrameTimeline
from aigen.workflow_graph import CheckFootingConfig, CompareAnimationsConfig, ComparisonGridConfig


_BACKGROUND = "#101725"
_SHOWN = "#35455c"
_LINE = "#4d6080"
_INK = "#e9f1fb"
_MUTED = "#b5c3d7"
_CYAN = "#59e1df"
_GOLD = "#ffca62"
_CORAL = "#ff9287"


def _read(path: Path) -> Image.Image:
    with open_image(path) as source:
        return source.convert("RGBA")


def comparison_grid(cells: Sequence[tuple[Sequence[str], bool]], config: ComparisonGridConfig) -> tuple[Image.Image, dict]:
    """Keep one pixel scale across the grid. A sequence occupies one cell in connection order."""
    rows, columns = config.labels
    if not columns:
        columns = [str(i + 1) for i in range(len(cells) // (len(rows) or 1))]
    if not rows:
        rows = [str(i + 1) for i in range(len(cells) // len(columns))]
    scale = config.scale
    font = ImageFont.load_default(size=14 if scale == 1 else 18)
    padding, gap, header = 10, 5, 40
    spacing = 2 * scale
    zoom = f"{scale}x"
    side = max(font.getbbox(name)[2] for name in [zoom, *rows]) + 3 * padding
    widths = [font.getbbox(name)[2] for name in columns]
    heights = [font.size] * len(rows)
    # Measure before allocating the canvas. Only one decoded frame needs to be live at a time.
    spans = []
    for index, (paths, upright) in enumerate(cells):
        row, col = divmod(index, len(columns))
        span = (len(paths) - 1) * spacing
        for path in paths:
            w, h = frame_size(path, upright=upright)
            span += w * scale
            heights[row] = max(heights[row], h * scale)
        spans.append(span)
        widths[col] = max(widths[col], span)

    stride = 2 * padding + gap
    canvas = Image.new("RGB", (side + sum(widths) + stride * len(columns),
                               header + sum(heights) + stride * len(rows)), _BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.font = font
    draw.text((side // 2, header // 2), zoom, fill=_GOLD, anchor="mm")
    records = []
    top = header
    for row, height in enumerate(heights):
        y = top + padding
        baseline = y + pivot_point((0, height), config.pivot)[1]
        draw.text((side // 2, y + height // 2), rows[row], fill=_CYAN, anchor="mm")
        left = side
        for col, width in enumerate(widths):
            middle = left + padding + width // 2
            if row == 0:
                draw.text((middle, header // 2), columns[col], fill=_INK, anchor="mm")
            draw.rectangle((left, top, left + width + 2 * padding - 1, y + height + padding - 1), fill="#889db4")
            index = row * len(columns) + col
            x = middle - spans[index] // 2
            frames = []
            paths, _ = cells[index]
            for path in paths:
                with open_image(Path(path)) as source:
                    frame = resampling_pixels(source)
                    if scale > 1:
                        frame = frame.resize((frame.width * scale, frame.height * scale), Image.Resampling.NEAREST)
                    level = baseline - pivot_point(frame.size, config.pivot)[1]
                    canvas.paste(frame, (x, level), frame if frame.mode == "RGBA" else None)
                    frames.append({"size": source.size, "box": (x, level, x + frame.width, level + frame.height)})
                    x += frame.width + spacing
            records.append({"row": row + 1, "column": col + 1, "frames": frames})
            left += width + stride
        top += height + stride
    return canvas, {"rows": rows, "columns": columns, "scale": scale, "pivot": config.pivot, "cells": records}


@dataclass(frozen=True)
class _Step:
    """What a foot does from one frame to the next, seen from the pivot."""

    left: int
    right: int
    x: int
    y: int
    error: float


def _steps(before: np.ndarray, after: np.ndarray, base_rows: int) -> list[_Step]:
    """Find each part that touches the floor again in the next frame, at most its own length away."""
    middle = before.shape[1] // 2
    touching, count = ndimage.label((before[-base_rows:, :, 3] > 0).any(0))
    steps = []
    for (span,) in ndimage.find_objects(touching, max_label=count):
        length = span.stop - span.start
        if length < base_rows:
            continue
        foot = before[:, span]
        visible = foot[..., 3] > 0
        found = []
        for x in range(max(-length, -span.start), min(length, before.shape[1] - span.stop) + 1):
            for y in range(-(base_rows // 2), base_rows // 2 + 1):
                there = np.roll(after[:, span.start + x:span.stop + x], -y, 0)
                error = np.abs(foot - there).max(2)[visible].mean()
                found.append((error, abs(x), abs(y), x, y))
        error, _, _, x, y = min(found)
        steps.append(_Step(span.start - middle, span.stop - middle, x, y, float(error)))
    return steps


def _standing(steps: Sequence[_Step], speed: float) -> _Step | None:
    """The foot that carries the figure: it stays on the floor and does not go ahead of the body."""
    ahead = 1 if speed > 0 else -1
    return min((step for step in steps if abs(step.y) <= 1 and step.x * ahead <= 1), key=lambda step: step.error, default=None)


def check_footing(paths: Sequence[Path], timeline: FrameTimeline, config: CheckFootingConfig) -> tuple[Image.Image, dict]:
    """Move the figure over a floor as a game does, and measure how far its standing foot slides."""
    if not config.speed:
        raise ValueError("Speed is how far the figure goes in one tick, and cannot be 0")
    frames = [_read(path) for path in paths]
    ticks = [float(duration * timeline.time_base * config.fps) for duration in timeline.durations]
    half = max(frame.width - frame.width // 2 for frame in frames)
    shown = 6 * config.base_rows
    feet = []
    for frame in frames:
        lower = Image.new("RGBA", (2 * half, shown))
        lower.paste(frame, (half - frame.width // 2, shown - frame.height))
        feet.append(lower)
    # Compare what is seen: hidden colors do not count.
    pixels = [np.asarray(lower.convert("RGBa"))[-4 * config.base_rows:].astype(np.int16) for lower in feet]
    records, standing, place = [], [], [0.0]
    for index, hold in enumerate(ticks):
        steps = _steps(pixels[index], pixels[(index + 1) % len(frames)], config.base_rows)
        foot = _standing(steps, config.speed)
        fits = max(1, round(-foot.x / config.speed)) if foot else None
        standing.append(foot)
        records.append({
            "frame": index + 1, "ticks": hold, "foot": (foot.left, foot.right) if foot else None,
            "slide": round(foot.x + config.speed * hold, 2) if foot else None, "ticks_that_fit": fits,
        })
        place.append(place[-1] + config.speed * hold)
    total = sum(abs(record["slide"] or 0) for record in records)
    fitting = [record["ticks_that_fit"] or round(record["ticks"]) for record in records]
    carried = [(foot.x, hold) for foot, hold in zip(standing, ticks) if foot]
    fitting_speed = round(-sum(x for x, _ in carried) / sum(hold for _, hold in carried), 2) if carried else None

    # Each frame at its place in the world, one below the other, and the first one again at the end.
    boxes = [lower.getchannel("A").getbbox() or (half, 0, half, 0) for lower in feet]
    around = [*range(len(frames)), 0]
    left = int(min(place[row] + boxes[index][0] for row, index in enumerate(around)) - half) - 4
    right = int(max(place[row] + boxes[index][2] for row, index in enumerate(around)) - half) + 4
    zoom = max(1, min(6, 1200 // (right - left)))
    side, top, height = 176, 48, (shown + 4) * zoom
    image = Image.new("RGB", (max(560, side + (right - left) * zoom), top + height * len(around)), _BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.font = ImageFont.load_default(size=13)
    draw.rectangle((side, top, image.width, image.height), fill=_SHOWN)
    for mark in range(-(-left // 10) * 10, right, 10):
        x = side + (mark - left) * zoom
        draw.line((x, top, x, image.height), fill=_MUTED if mark % 50 == 0 else _LINE)
    for row, index in enumerate(around):
        floor = top + (row + 1) * height - 3 * zoom
        x = side + (round(place[row]) - half - left) * zoom
        figure = feet[index].resize((2 * half * zoom, shown * zoom), Image.Resampling.NEAREST)
        image.paste(figure, (x, floor - figure.height), figure)
        draw.line((side, floor, image.width, floor), fill=_LINE)
        draw.text((10, floor - 34), f"#{index + 1:02}", fill=_INK)
        if row == len(frames):
            draw.text((44, floor - 34), "again", fill=_MUTED)
            break
        foot, record = standing[index], records[index]
        draw.text((44, floor - 34), f"{ticks[index]:g} ticks", fill=_MUTED)
        if foot is None:
            draw.text((10, floor - 16), "no standing foot", fill=_MUTED)
            continue
        draw.text((10, floor - 16), f"slides {record['slide']:+g}", fill=_CORAL if abs(record["slide"]) >= abs(config.speed) else _GOLD)
        draw.text((90, floor - 16), f"fits {record['ticks_that_fit']}", fill=_MUTED)
        draw.rectangle((x + (half + foot.left) * zoom, floor + 1, x + (half + foot.right) * zoom - 1, floor + zoom), fill=_GOLD)
    draw.text((10, 6), f"FOOTING    speed {config.speed:g}    /    {sum(ticks):g} ticks    /    slides {total:g} px in all", fill=_CYAN)
    draw.text((10, 24), f"Speed that fits these ticks    {fitting_speed or 'none'}    /    holds that fit this speed    {' '.join(map(str, fitting))}", fill=_GOLD)
    return image, {"speed": config.speed, "ticks": sum(ticks), "slide": round(total, 2), "speed_that_fits": fitting_speed,
                   "holds_that_fit": fitting, "frames": records}


def _lab(rgb: np.ndarray) -> np.ndarray:
    """Colors in CIE Lab, where equal distances look about equally different."""
    linear = rgb / 255
    linear = np.where(linear > 0.04045, ((linear + 0.055) / 1.055) ** 2.4, linear / 12.92)
    xyz = linear @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / (0.9505, 1, 1.089)
    x, y, z = np.moveaxis(np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116), -1, 0)
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], -1)


@dataclass(frozen=True)
class _MainColor:
    share: float
    rgb: tuple[int, int, int]
    lab: np.ndarray


def _main_colors(pixels: np.ndarray, centers: np.ndarray) -> list[_MainColor | None]:
    """What each of the main colors is here, when at least 1 % of the figure has it."""
    lab = _lab(pixels)
    nearest = ((lab[:, None] - centers[None]) ** 2).sum(2).argmin(1)
    colors: list[_MainColor | None] = []
    for index in range(len(centers)):
        own = nearest == index
        if own.mean() < 0.01:
            colors.append(None)
            continue
        colors.append(_MainColor(float(own.mean()), tuple(int(value) for value in np.median(pixels[own], 0)), np.median(lab[own], 0)))
    return colors


def compare_animations(sequences: Sequence[Sequence[Path]], config: CompareAnimationsConfig) -> tuple[Image.Image, dict]:
    """Every animation in a row on one floor, around its pivot, with its colors beside those of the first."""
    names = [line.split() for line in config.names.splitlines() if line.strip()] or [[str(number)] for number in range(1, len(sequences) + 1)]
    if len(names) != len(sequences):
        raise ValueError(f"There are {len(names)} names for {len(sequences)} animations")
    if any(len(words) > 2 or not words[-1].isdecimal() and len(words) == 2 for words in names):
        raise ValueError("Names needs a line per animation: name [number of its first frame]")
    label, gap, chip = 18, 4, 16
    rows, records, centers, first = [], [], None, None
    for words, paths in zip(names, sequences):
        frames = [_read(path) for path in paths]
        arrays = [np.asarray(frame) for frame in frames]
        pixels = np.concatenate([array[array[..., 3] >= 128][:, :3] for array in arrays]).astype(np.float64)
        if not len(pixels):
            raise ValueError(f"{words[0]} has no visible pixels")
        if centers is None:
            quantized = Image.fromarray(pixels[None].astype(np.uint8)).quantize(
                config.colors, Image.Quantize.MEDIANCUT, kmeans=4, dither=Image.Dither.NONE)
            used = len(quantized.getcolors())
            centers = _lab(np.array(quantized.getpalette()[:used * 3], dtype=np.float64).reshape(-1, 3))
        colors = _main_colors(pixels, centers)
        first = first or colors
        both = [(a, b, float(np.linalg.norm(a.lab - b.lab))) for a, b in zip(first, colors) if a and b]
        difference = sum(b.share * away for _, b, away in both) / sum(b.share for _, b, _ in both) if both else None
        size = max(frame.width for frame in frames), max(frame.height for frame in frames)
        number = int(words[1]) if len(words) == 2 else 1
        records.append({
            "name": words[0], "frames": len(frames), "size": size,
            "color_difference": None if difference is None else round(difference, 1),
            "colors": [{"first": a.rgb, "here": b.rgb, "share": round(b.share, 3), "difference": round(away, 1)} for a, b, away in both],
        })
        rows.append((words[0], number, frames, size, both))
    cells = [(size[0] * config.scale + gap, size[1] * config.scale + gap) for _, _, _, size, _ in rows]
    fits = [min(len(row[2]), max(1, (config.width - gap) // cell[0])) for row, cell in zip(rows, cells)]
    lines = [-(-len(row[2]) // columns) for row, columns in zip(rows, fits)]
    width = max(gap + max(cell[0] * columns for cell, columns in zip(cells, fits)), 460 + chip * config.colors)
    image = Image.new("RGB", (width, sum(label + count * (cell[1] + label) for count, cell in zip(lines, cells))), _BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.font = ImageFont.load_default(size=13)
    top = 0
    for (name, number, frames, size, both), cell, columns, count, record in zip(rows, cells, fits, lines, records):
        draw.text((gap, top), name, fill=_CYAN)
        draw.text((180, top), f"{len(frames)} frames, up to {size[0]} x {size[1]}", fill=_MUTED)
        draw.text((360, top), f"color {record['color_difference']}" if both else "other colors", fill=_GOLD)
        # Above the color in the first animation, below what it is here.
        for index, (there, here, _) in enumerate(both):
            x = 450 + index * chip
            draw.rectangle((x, top + 2, x + chip - 3, top + 8), fill=there.rgb)
            draw.rectangle((x, top + 9, x + chip - 3, top + 15), fill=here.rgb)
        top += label
        for index, frame in enumerate(frames):
            row, column = divmod(index, columns)
            x, y = gap + column * cell[0], top + row * (cell[1] + label)
            if not column:
                draw.rectangle((0, y, width, y + cell[1] - 1), fill=_SHOWN)
            across, down = pivot_point((cell[0] - gap, cell[1] - gap), config.pivot)
            across, down = x + across, y + 2 + down
            draw.line((across, y, across, y + cell[1] - 1), fill=_LINE)
            draw.line((x, down, x + cell[0] - gap - 1, down), fill=_LINE)
            if config.scale > 1:
                frame = frame.resize((frame.width * config.scale, frame.height * config.scale), Image.Resampling.NEAREST)
            left, above = pivot_point(frame.size, config.pivot)
            image.paste(frame, (across - left, down - above), frame)
            draw.text((x, y + cell[1]), str(number + index), fill=_MUTED)
        top += count * (cell[1] + label)
    return image, {"animations": records}
