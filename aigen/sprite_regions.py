"""Connected alpha regions shared by sheet cutting and visual inspection."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


_NEIGHBORS = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class Region:
    label: int
    x: slice
    y: slice

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x.start, self.y.start, self.x.stop, self.y.stop


@dataclass(frozen=True)
class AlphaRegions:
    labels: np.ndarray
    areas: np.ndarray
    ignored: int

    def boxes(self) -> list[Region]:
        boxes = ndimage.find_objects(self.labels, max_label=len(self.areas))
        return [Region(label, x, y) for label, (y, x) in enumerate(boxes, 1)]

    def rows(self) -> list[list[Region]]:
        """Group vertical centers sharing a row, then read left to right."""
        boxes = self.boxes()
        boxes.sort(key=lambda box: box.y.start + box.y.stop)
        rows: list[list[Region]] = []
        bottom = 0
        for region in boxes:
            if region.y.start + region.y.stop >= 2 * bottom:
                rows.append([])
                bottom = region.y.stop
            else:
                bottom = min(bottom, region.y.stop)
            rows[-1].append(region)
        for row in rows:
            row.sort(key=lambda box: box.x.start + box.x.stop)
        return rows


def alpha_regions(alpha: np.ndarray, threshold: int, min_area: int, margin: int = 0) -> AlphaRegions:
    mask = alpha >= threshold
    if margin:
        if 2 * margin >= min(mask.shape):
            raise ValueError("Margin leaves no sheet to inspect")
        mask[:margin] = mask[-margin:] = False
        mask[:, :margin] = mask[:, -margin:] = False
    labels, count = ndimage.label(mask, structure=_NEIGHBORS)
    areas = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    if min_area > 1 and np.any(areas < min_area):
        # Remove specks before producing Python objects for their bounds.
        keep = areas >= min_area
        areas = areas[keep]
        lookup = np.zeros(count + 1, dtype=labels.dtype)
        lookup[1:][keep] = np.arange(1, len(areas) + 1, dtype=labels.dtype)
        labels = lookup[labels]
    return AlphaRegions(labels, areas, count - len(areas))
