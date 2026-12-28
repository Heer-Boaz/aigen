"""Row-major sheet I/O for transparent animation frames."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from aigen.image_dimensions import Box, Point
from aigen.image_io import open_image
from aigen.sprite_regions import AlphaRegions, alpha_regions
from aigen.workflow_graph import PackSpriteSheetConfig, SplitSpriteSheetConfig


def _intervals(length: int, count: int, margin: int, spacing: int, size: int) -> list[tuple[int, int]]:
    if size:
        if 2 * margin + count * size + (count - 1) * spacing > length:
            raise ValueError(f"Cannot fit {count} cells of {size}px into {length}px with margin {margin} and spacing {spacing}")
        return [(start, start + size) for start in range(margin, margin + count * (size + spacing), size + spacing)]
    available = length - 2 * margin - (count - 1) * spacing
    if available < count:
        raise ValueError(f"Cannot fit {count} cells into {length}px with margin {margin} and spacing {spacing}")
    # Distribute remainder pixels. Discarding them shifts each subsequent cell.
    return [
        (margin + i * spacing + i * available // count, margin + i * spacing + (i + 1) * available // count)
        for i in range(count)
    ]


def _auto_frames(sheet: Image.Image, regions: AlphaRegions, expected: int) -> Iterator[Image.Image]:
    count = len(regions.areas)
    if not count:
        raise ValueError("No visible regions. Lower the alpha threshold or minimum area")
    if expected and count != expected:
        raise ValueError(f"Expected {expected} frames, found {count} regions. Use Inspect sprite sheet to check "
                         "the minimum area and alpha threshold, or use a grid for touching poses")
    if count == 1 and regions.areas[0] == sheet.width * sheet.height:
        raise ValueError("Auto needs transparent gaps. Use grid mode for an opaque sheet")
    boxes = [region for row in regions.rows() for region in row]
    width = max(r.x.stop - r.x.start for r in boxes)
    height = max(r.y.stop - r.y.start for r in boxes)
    pixels = np.asarray(sheet)
    for region in boxes:
        selection = region.y, region.x
        mask = regions.labels[selection] == region.label
        crop = Image.fromarray(np.where(mask[..., None], pixels[selection], 0))
        frame = Image.new("RGBA", (width, height))
        frame.paste(crop, (width // 2 - crop.width // 2, height // 2 - crop.height // 2))
        yield frame


def parse_areas(text: str) -> list[tuple[int, ...]]:
    """Lines of `left top right bottom`, or of three or more points `x y` around an outline."""
    areas = []
    for line in filter(str.strip, text.splitlines()):
        try:
            area = tuple(map(int, line.split()))
        except ValueError:
            raise ValueError(f"An area has whole numbers: {line!r}") from None
        if len(area) < 4 or len(area) % 2:
            raise ValueError(f"An area needs left top right bottom, or three or more points x y: {line!r}")
        if min(area) < 0 or len(area) == 4 and (area[0] >= area[2] or area[1] >= area[3]):
            raise ValueError(f"An area runs from the left top to the right bottom, from 0: {line!r}")
        areas.append(area)
    if not areas:
        raise ValueError("Areas needs a line per frame: left top right bottom")
    return areas


def parse_rectangle(text: str, label: str) -> Box | None:
    if not text.strip():
        return None
    areas = parse_areas(text)
    if len(areas) != 1 or len(areas[0]) != 4:
        raise ValueError(f"{label} is one rectangle: left top right bottom in pixels")
    return areas[0]


def polygon_mask(box: Box, points: Iterable[Point]) -> Image.Image:
    """Include the outline pixels and translate only the mask, never the source."""
    left, top, right, bottom = box
    mask = Image.new("1", (right - left, bottom - top))
    # Pillow inverts a mode 1 sample byte by byte. Use 255 so its inverse is zero.
    ImageDraw.Draw(mask).polygon([(x - left, y - top) for x, y in points], fill=255)
    return mask


def _cut_areas(sheet: Image.Image, regions: AlphaRegions, areas: Sequence[tuple[int, ...]]) -> Iterator[Image.Image]:
    pixels = np.where((regions.labels > 0)[..., None], np.asarray(sheet), 0)
    for number, area in enumerate(areas, 1):
        # An outline includes the pixels that it runs over.
        box = area if len(area) == 4 else (min(area[::2]), min(area[1::2]), max(area[::2]) + 1, max(area[1::2]) + 1)
        left, top, right, bottom = box
        if right > sheet.width or bottom > sheet.height:
            raise ValueError(f"Area {number} sticks out of the sheet of {sheet.width}x{sheet.height}")
        frame = pixels[top:bottom, left:right]
        if len(area) > 4:
            outline = polygon_mask(box, zip(area[::2], area[1::2]))
            frame = np.where(np.asarray(outline)[..., None], frame, 0)
        yield Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8))


def split_sprite_sheet(sheet: Image.Image, config: SplitSpriteSheetConfig) -> Iterator[Image.Image]:
    """Keep local cell coordinates on a common canvas, even when a region crosses a grid line."""
    if sheet.mode != "RGBA":
        sheet = sheet.convert("RGBA")
    if config.mode != "grid":
        regions = alpha_regions(np.asarray(sheet.getchannel("A")), config.threshold, config.min_area,
                                0 if config.mode == "areas" else config.margin)
        if config.mode == "auto":
            yield from _auto_frames(sheet, regions, config.count)
            return
        if config.mode == "areas":
            yield from _cut_areas(sheet, regions, parse_areas(config.areas))
            return
    xs = _intervals(sheet.width, config.columns, config.margin, config.spacing, config.cell_width)
    ys = _intervals(sheet.height, config.rows, config.margin, config.spacing, config.cell_height)
    width = max(end - start for start, end in xs)
    height = max(end - start for start, end in ys)
    count = config.count or config.columns * config.rows
    if config.mode == "grid":
        for index in range(count):
            row, col = divmod(index, config.columns)
            left, right = xs[col]
            top, bottom = ys[row]
            frame = sheet.crop((left, top, right, bottom))
            if frame.size != (width, height):
                padded = Image.new("RGBA", (width, height))
                padded.paste(frame)
                frame = padded
            yield frame
        return

    # Compare doubled centers to doubled gutter midpoints, without rounding half pixels.
    vertical = [a[1] + b[0] for a, b in zip(xs, xs[1:])]
    horizontal = [a[1] + b[0] for a, b in zip(ys, ys[1:])]
    owner = np.zeros(len(regions.areas) + 1, dtype=np.int32)
    left_pad, top_pad = int(width * config.room), int(height * config.room)
    right_pad = int(width * (1 + 2 * config.room)) - width - left_pad
    bottom_pad = int(height * (1 + 2 * config.room)) - height - top_pad
    for region in regions.boxes():
        x, y = region.x, region.y
        row = bisect_right(horizontal, y.start + y.stop)
        col = bisect_right(vertical, x.start + x.stop)
        index = row * config.columns + col
        if index >= count:
            continue
        owner[region.label] = index + 1
        left, top = xs[col][0], ys[row][0]
        left_pad = max(left_pad, left - x.start)
        right_pad = max(right_pad, x.stop - left - width)
        top_pad = max(top_pad, top - y.start)
        bottom_pad = max(bottom_pad, y.stop - top - height)

    assigned = np.bincount(owner, minlength=count + 1)
    missing = np.flatnonzero(assigned[1:] == 0)
    if missing.size:
        raise ValueError(
            f"No component in frame {missing[0] + 1}. Check the grid, threshold and minimum area. "
            "Use grid mode for touching poses or intentional empty cells."
        )
    # Lookup once per pixel, then visit only the expanded cell for each frame.
    owners = owner[regions.labels]
    pixels = np.asarray(sheet)
    size = width + left_pad + right_pad, height + top_pad + bottom_pad
    for index in range(count):
        row, col = divmod(index, config.columns)
        x, y = xs[col][0] - left_pad, ys[row][0] - top_pad
        window = np.s_[max(0, y):y + size[1], max(0, x):x + size[0]]
        selected = np.where((owners[window] == index + 1)[..., None], pixels[window], 0)
        frame = Image.new("RGBA", size)
        frame.paste(Image.fromarray(selected), (max(0, -x), max(0, -y)))
        yield frame


def pack_sprite_sheet(paths: Sequence[Path], config: PackSpriteSheetConfig) -> Image.Image:
    """Pack without resampling or alpha compositing. Unused cells stay transparent."""
    columns = config.columns
    rows = (len(paths) + columns - 1) // columns
    margin, spacing = config.margin, config.spacing
    for index, path in enumerate(paths):
        with open_image(path) as source:
            if index == 0:
                width, height = source.size
                sheet = Image.new("RGBA", (
                    2 * margin + columns * width + (columns - 1) * spacing,
                    2 * margin + rows * height + (rows - 1) * spacing,
                ))
            elif source.size != (width, height):
                raise ValueError(f"Frame {index + 1} differs from {width}x{height}. Use Fit frames before packing")
            row, col = divmod(index, columns)
            frame = source if source.mode == "RGBA" else source.convert("RGBA")
            sheet.paste(frame, (margin + col * (width + spacing), margin + row * (height + spacing)))
    return sheet
