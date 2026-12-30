"""Take the background away from drawings, sprite sheets and video frames."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from aigen.image_dimensions import Box
from aigen.image_io import open_image
from aigen.sprite_regions import alpha_regions
from aigen.sprite_sheets import parse_rectangle
from aigen.workflow_graph import CutOutFramesConfig


def remove_flat_background(image: Image.Image, tolerance: int, enclosed: bool) -> Image.Image:
    """The background has the color that the edge of the picture shows most.

    Outlines and clothes can have that color too, so it only goes where it reaches the edge, unless `enclosed`."""
    pixels = np.array(image.convert("RGBA"))
    visible = pixels[..., 3] > 0
    edge = np.ones(visible.shape, dtype=bool)
    edge[1:-1, 1:-1] = False
    colors, counts = np.unique(pixels[edge & visible][:, :3], axis=0, return_counts=True)
    if not len(colors):
        raise ValueError("The edge of the picture is transparent, so it has no background color")
    distance = np.abs(pixels[..., :3].astype(np.int16) - colors[counts.argmax()]).max(axis=2)
    background = distance <= tolerance
    if not enclosed:
        # What is already transparent does not close an area off. A diagonal line of a drawing does.
        labels, _ = ndimage.label(background | ~visible)
        outside = np.unique(labels[edge])
        background &= np.isin(labels, outside[outside > 0])
    pixels[background] = 0
    return Image.fromarray(pixels)


def fill_openings(figure: np.ndarray, area: Box) -> np.ndarray:
    """The figure without the enclosed openings that have their middle in the area."""
    left, top, right, bottom = area
    openings, _ = ndimage.label(ndimage.binary_fill_holes(figure) & ~figure)
    filled = figure.copy()
    for label, (y, x) in enumerate(ndimage.find_objects(openings), 1):
        if 2 * left <= x.start + x.stop <= 2 * right and 2 * top <= y.start + y.stop <= 2 * bottom:
            filled[y, x] |= openings[y, x] == label
    return filled


def cut_out_frames(paths: Sequence[Path], config: CutOutFramesConfig) -> Iterator[Image.Image]:
    """The figure of each frame, found by a model that knows drawn figures, without what lies loose and is smaller than the minimum area."""
    from aigen.keyframe_segmentation import AnimeForegroundSegmenter, AnimeSegmentationConfig
    from aigen.sam_commands import _clean_mask

    solid = parse_rectangle(config.solid, "Solid")
    with closing(AnimeForegroundSegmenter(AnimeSegmentationConfig())) as segmenter:
        for number, path in enumerate(paths, 1):
            with open_image(path) as source:
                pixels = np.asarray(source.convert("RGB"))
            figure = segmenter.segment_image(pixels) > 0.5
            if solid:
                figure = fill_openings(figure, solid)
            mask = _clean_mask(figure, grow=config.grow, feather=0, fill_holes=False,
                               largest_component=False, invert=False)
            mask = alpha_regions(mask, 1, config.min_area).labels > 0
            if not mask.any():
                raise ValueError(f"No figure found in frame {number}")
            yield Image.fromarray(np.where(mask[..., None], np.dstack([pixels, np.full(mask.shape, 255, np.uint8)]), 0))
