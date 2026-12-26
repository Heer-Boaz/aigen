"""Row-major sheet I/O for transparent animation frames."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from aigen.image_io import open_image
from aigen.workflow_graph import PackSpriteSheetConfig, SplitSpriteSheetConfig


def _intervals(length: int, count: int, margin: int, spacing: int) -> list[tuple[int, int]]:
    available = length - 2 * margin - (count - 1) * spacing
    if available < count:
        raise ValueError(f"Cannot fit {count} cells into {length}px with margin {margin} and spacing {spacing}")
    # Distribute remainder pixels. Discarding them shifts each subsequent cell.
    return [
        (margin + i * spacing + i * available // count, margin + i * spacing + (i + 1) * available // count)
        for i in range(count)
    ]


def split_sprite_sheet(sheet: Image.Image, config: SplitSpriteSheetConfig) -> Iterator[Image.Image]:
    """Keep local cell coordinates on a common canvas, even when a region crosses a grid line."""
    xs = _intervals(sheet.width, config.columns, config.margin, config.spacing)
    ys = _intervals(sheet.height, config.rows, config.margin, config.spacing)
    width = max(end - start for start, end in xs)
    height = max(end - start for start, end in ys)
    count = config.count or config.columns * config.rows
    if sheet.mode != "RGBA":
        sheet = sheet.convert("RGBA")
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

    alpha = np.asarray(sheet.getchannel("A"))
    mask = alpha >= config.threshold
    if config.margin:
        mask[:config.margin] = mask[-config.margin:] = False
        mask[:, :config.margin] = mask[:, -config.margin:] = False
    labels, parts = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    areas = np.bincount(labels.ravel()) if config.min_area > 1 else None
    # Compare doubled centers to doubled gutter midpoints, without rounding half pixels.
    vertical = [a[1] + b[0] for a, b in zip(xs, xs[1:])]
    horizontal = [a[1] + b[0] for a, b in zip(ys, ys[1:])]
    owner = np.zeros(parts + 1, dtype=np.int32)
    left_pad = right_pad = top_pad = bottom_pad = 0
    for label, (y, x) in enumerate(ndimage.find_objects(labels, max_label=parts), 1):
        if areas is not None and areas[label] < config.min_area:
            continue
        row = bisect_right(horizontal, y.start + y.stop)
        col = bisect_right(vertical, x.start + x.stop)
        index = row * config.columns + col
        if index >= count:
            continue
        owner[label] = index + 1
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
    owners = owner[labels]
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
