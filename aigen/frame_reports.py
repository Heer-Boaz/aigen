"""Frame inspection and A/B reports. All measurements use source pixels."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps
from scipy import ndimage

from aigen.animation_frames import alpha_bounds
from aigen.image_dimensions import size_within_bounds
from aigen.image_io import open_image
from aigen.workflow_graph import CompareFramesConfig, InspectFramesConfig


_INK = "#e9f1fb"
_MUTED = "#b5c3d7"
_CYAN = "#59e1df"
_GOLD = "#ffca62"
_CORAL = "#ff9287"
_GAP = 8
_HEADER = 48


def _grid(count: int, columns: int, width: int, height: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    rows = (count + columns - 1) // columns
    image = Image.new("RGB", ((width + _GAP) * columns + _GAP, _HEADER + (height + _GAP) * rows), "#101725")
    draw = ImageDraw.Draw(image)
    draw.font = ImageFont.load_default(size=13)
    return image, draw


def _card(draw: ImageDraw.ImageDraw, i: int, columns: int, width: int, height: int) -> tuple[int, int]:
    row, col = divmod(i, columns)
    x, y = _GAP + col * (width + _GAP), _HEADER + row * (height + _GAP)
    draw.rounded_rectangle((x, y, x + width - 1, y + height - 1), radius=5, fill="#212e41")
    return x, y


def _read(path: Path) -> Image.Image:
    with open_image(path) as source:
        return source.convert("RGBA")


def _preview(frame: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Neutral background for alpha, nearest for enlargement and area filtering for reduction."""
    if frame.size != size:
        frame = frame.resize(size, Image.Resampling.BOX if frame.width > size[0] else Image.Resampling.NEAREST)
    preview = Image.new("RGB", size, "#35455c")
    preview.paste(frame, mask=frame.getchannel("A"))
    return preview


def inspect_frames(paths: Sequence[Path], config: InspectFramesConfig) -> tuple[Image.Image, dict]:
    tile = config.tile_size
    width, height = max(204, tile + 16), tile + 72
    columns = min(config.columns, len(paths))
    sheet, draw = _grid(len(paths), columns, width, height)
    records = []
    for i, path in enumerate(paths):
        frame = _read(path)
        alpha = np.asarray(frame.getchannel("A"))
        labels, count = ndimage.label(alpha >= config.threshold, structure=np.ones((3, 3), dtype=bool))
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        keep = sizes >= config.min_area
        keep[0] = False
        regions = int(keep.sum())
        bounds = alpha_bounds(keep[labels], config.base_rows)
        record = {
            "frame": i + 1, "size": frame.size, "regions": regions, "ignored_regions": count - regions,
            "visible_pixels": int(sizes[keep].sum()), "partial_alpha_pixels": int(((alpha > 0) & (alpha < 255)).sum()),
            "bounds": bounds.box if bounds else None, "base": bounds.base if bounds else None, "edges": [],
        }
        records.append(record)
        x, y = _card(draw, i, columns, width, height)
        size = size_within_bounds(*frame.size, tile, tile)
        ox, oy = x + (width - size[0]) // 2, y + 26 + (tile - size[1]) // 2
        sheet.paste(_preview(frame, size), (ox, oy))
        draw.text((x + 9, y + 6), f"#{i + 1:02}   {frame.width} x {frame.height}", fill=_INK)
        if bounds is None:
            draw.text((x + 9, y + tile + 34), "EMPTY", fill=_CORAL)
            continue

        l, t, r, b = bounds.box
        edges = [edge for edge, hit in (("left", l == 0), ("top", t == 0),
                                       ("right", r == frame.width), ("bottom", b == frame.height)) if hit]
        record["edges"] = edges
        sx, sy = size[0] / frame.width, size[1] / frame.height
        x0, y0 = ox + int(l * sx), oy + int(t * sy)
        x1, y1 = ox + round(r * sx) - 1, oy + round(b * sy) - 1
        draw.rectangle((x0 - 1, y0 - 1, x1 + 1, y1 + 1), outline=_CORAL if edges else _CYAN)
        start, end = bounds.base
        center = (start + end) / 2
        bx = ox + round(center * sx)
        draw.line((ox + int(start * sx), y1 + 2, ox + round(end * sx), y1 + 2), fill=_GOLD, width=2)
        draw.line((bx, y1 - 2, bx, y1 + 5), fill=_GOLD, width=2)
        draw.text((x + 9, y + tile + 32), f"{r - l} x {b - t}   /   Regions {regions}", fill=_MUTED)
        draw.text((x + 9, y + tile + 50), f"Base  x {center:g}    y {b}", fill=_GOLD)
        if edges:
            draw.text((x + width - 9, y + 6), "EDGE", anchor="ra", fill=_CORAL)

    empty = sum(item["bounds"] is None for item in records)
    edges = sum(bool(item["edges"]) for item in records)
    draw.text((16, 6), f"FRAMES    {len(records)}", fill=_CYAN)
    draw.text((16, 24), f"Empty {empty}    /    Edge {edges}    /    Alpha {config.threshold}", fill=_MUTED)
    return sheet, {"frames": records, "empty": empty, "edge_contacts": edges}


def _pairs(paths: Sequence[Path], reference: Sequence[Path] | None,
           pairing: str) -> Iterator[tuple[int, int, Image.Image, Image.Image]]:
    if reference is not None:
        if len(reference) not in (1, len(paths)):
            raise ValueError(f"Expected one reference or {len(paths)} matching frames, got {len(reference)}")
        fixed = _read(reference[0]) if len(reference) == 1 else None
        for i, path in enumerate(paths):
            yield (0 if fixed else i), i, fixed if fixed else _read(reference[i]), _read(path)
        return
    if len(paths) < 2:
        raise ValueError("Compare frames needs two or more frames or a connected reference")
    first = previous = _read(paths[0])
    for i in range(1, len(paths)):
        current = _read(paths[i])
        if pairing == "first":
            yield 0, i, first, current
        else:
            yield i - 1, i, previous, current
        previous = current
    if pairing == "loop":
        yield len(paths) - 1, 0, previous, first


def compare_frames(paths: Sequence[Path], reference: Sequence[Path] | None,
                   config: CompareFramesConfig) -> tuple[Image.Image, dict]:
    count = len(paths) if reference or config.pairing == "loop" else len(paths) - 1
    views = 2 if config.view == "side-by-side" else 3
    tile = config.tile_size
    width, height = max(280, views * (tile + 4) + 12), tile + 56
    columns = min(config.columns, max(1, count))
    sheet, draw = _grid(count, columns, width, height)
    records = []
    pairing = "reference" if reference else config.pairing
    draw.text((16, 6), f"COMPARE    {pairing.upper()}    /    {config.view.upper()}", fill=_CYAN)
    for i, (a, b, before, after) in enumerate(_pairs(paths, reference, config.pairing)):
        if before.size != after.size:
            raise ValueError(f"Frame sizes differ in pair {a + 1} -> {b + 1} "
                             f"({before.size} and {after.size}). Use Fit frames before comparing")
        # RGBa is premultiplied. Hidden RGB beneath fully transparent pixels has no visible delta.
        delta = ImageChops.difference(before.convert("RGBa"), after.convert("RGBa"))
        values = np.asarray(delta)
        peak = values.max(axis=2)
        maximum = int(peak.max())
        if config.tolerance:
            peak[peak <= config.tolerance] = 0
        changed = int(np.count_nonzero(peak))
        mae = float(values.mean())
        records.append({"from": a + 1, "to": b + 1, "size": after.size, "changed_pixels": changed,
                        "mean_absolute_error": mae, "max_error": maximum})
        x, y = _card(draw, i, columns, width, height)
        size = size_within_bounds(*after.size, tile, tile)
        left, right = _preview(before, size), _preview(after, size)
        panels = [left, right]
        if config.view == "overlay":
            panels.append(Image.blend(left, right, 0.5))
        elif config.view == "difference":
            intensity = Image.fromarray(peak).resize(size, Image.Resampling.BOX if size[0] < after.width else Image.Resampling.NEAREST)
            panels.append(ImageOps.colorize(intensity, "#151f30", "#fff1bd", mid="#ff6245", midpoint=72))
        ox = x + (width - views * (size[0] + 4) + 4) // 2
        oy = y + 26 + (tile - size[1]) // 2
        for j, panel in enumerate(panels):
            sheet.paste(panel, (ox + j * (size[0] + 4), oy))
        label = f"REF {a + 1:02}   /   #{b + 1:02}" if reference else f"#{a + 1:02}   ->   #{b + 1:02}"
        draw.text((x + 9, y + 6), label, fill=_INK)
        if pairing == "loop" and b == 0:
            draw.text((x + width - 9, y + 6), "LOOP", anchor="ra", fill=_GOLD)
        draw.text((x + 9, y + tile + 32), f"{changed} px    /    MAE {mae:.3f}", fill=_MUTED)
    identical = sum(item["changed_pixels"] == 0 for item in records)
    draw.text((16, 24), f"Pairs {count}    /    Unchanged {identical}    /    Tol {config.tolerance}", fill=_MUTED)
    return sheet, {"pairing": pairing, "pairs": records, "unchanged": identical, "tolerance": config.tolerance}
