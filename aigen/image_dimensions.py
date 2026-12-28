from __future__ import annotations

from math import gcd, log, sqrt
from typing import Sequence


Box = tuple[int, int, int, int]
Point = tuple[int, int]


def parse_point(text: str, label: str) -> Point:
    try:
        x, y = map(int, text.split())
    except ValueError:
        raise ValueError(f"{label} needs two whole numbers x y") from None
    return x, y


def intersection(a: Box, b: Box) -> Box | None:
    """Intersect half-open rectangles in the same coordinate system."""
    x, y = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    return (x, y, right, bottom) if x < right and y < bottom else None


def pivot_point(size: tuple[int, int], pivot: str) -> tuple[int, int]:
    """The middle of the bottom edge or the middle of the whole frame."""
    return size[0] // 2, size[1] if pivot == "bottom" else size[1] // 2


def size_within_bounds(width: int, height: int, max_width: int, max_height: int) -> tuple[int, int]:
    """Scale proportionally to the limiting dimension. Zero leaves one axis free."""
    if not max_height or (max_width and max_width * height <= max_height * width):
        return max_width, max(1, round(height * (max_width / width)))
    return max(1, round(width * (max_height / height))), max_height


def parse_aspect_ratio(value: str) -> tuple[int, int]:
    width_text, separator, height_text = value.partition(":")
    if not separator:
        raise ValueError("aspect ratio must use W:H")
    width = int(width_text)
    height = int(height_text)
    return normalized_aspect_ratio(width, height)


def normalized_aspect_ratio(width: int, height: int) -> tuple[int, int]:
    if width < 1 or height < 1:
        raise ValueError("aspect ratio values must be positive integers")
    divisor = gcd(width, height)
    return width // divisor, height // divisor


def closest_aspect_match(
    aspect_ratio: tuple[int, int],
    candidates: Sequence[tuple[int, int]],
) -> tuple[int, int]:
    target = log(aspect_ratio[0] / aspect_ratio[1])
    return min(
        candidates,
        key=lambda candidate: abs(log(candidate[0] / candidate[1]) - target),
    )


def pixel_area_canvas_size(
    aspect_ratio: tuple[int, int],
    *,
    target_pixels: int,
    alignment: int,
) -> tuple[int, int]:
    ratio_width, ratio_height = aspect_ratio
    scale = sqrt(target_pixels / (ratio_width * ratio_height))
    return (
        int(ratio_width * scale) // alignment * alignment,
        int(ratio_height * scale) // alignment * alignment,
    )
