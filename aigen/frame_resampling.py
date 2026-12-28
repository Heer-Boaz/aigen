"""Sample a fixed sprite canvas, retaining fractional coverage until the hard alpha decision."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from aigen.image_dimensions import parse_aspect_ratio, pivot_point
from aigen.image_io import fit_image_canvas
from aigen.workflow_graph import ScaleFramesConfig


Box = tuple[float, float, float, float]
Window = tuple[int, int, int, int]
Phase = tuple[float, float]


def _canvas(image: Image.Image, config: ScaleFramesConfig) -> tuple[Image.Image, tuple[int, int], Box]:
    if config.mirror:
        image = ImageOps.mirror(image)
    pw, ph = parse_aspect_ratio(config.pixel_aspect)
    if pw != ph:
        width = max(1, round(image.width * ph / pw))
        image = fit_image_canvas(image, (width, image.height), "stretch", stretch_resample=Image.Resampling.LANCZOS)
    factor = config.factor
    if not config.keep_pivot:
        size = max(1, round(image.width * factor)), max(1, round(image.height * factor))
        return image, size, (0, 0, *image.size)

    x, y = pivot_point(image.size, config.pivot)
    half = math.ceil((image.width - x) * factor)
    rise = math.ceil(max(y, image.height - y) * factor)
    middle, above = math.ceil(half / factor), math.ceil(rise / factor)
    sides = 1 if config.pivot == "bottom" else 2
    canvas = Image.new("RGBA", (2 * middle, sides * above))
    canvas.paste(image, (middle - x, above - y))
    box = middle - half / factor, above - rise / factor, middle + half / factor, above + (sides - 1) * rise / factor
    return canvas, (2 * half, sides * rise), box


def _areas(lines: np.ndarray, count: int, start: float, stop: float) -> np.ndarray:
    """Integrate pixel intervals on the first axis. Linear interpolation of a prefix sum gives exact coverage."""
    cuts = np.linspace(start, stop, count + 1).clip(0, len(lines))
    indices = cuts.astype(np.intp)
    fraction = (cuts - indices).astype(np.float32)[:, None, None]
    sums = np.empty((len(lines) + 1, *lines.shape[1:]), dtype=np.float64)
    sums[0] = 0
    np.cumsum(lines, axis=0, dtype=np.float64, out=sums[1:])
    samples = sums[indices]
    samples += lines[np.minimum(indices, len(lines) - 1)] * fraction
    return (np.diff(samples, axis=0) * (count / (stop - start))).astype(np.float32)


def area_average(pixels: np.ndarray, size: tuple[int, int], box: Box) -> np.ndarray:
    left, top, right, bottom = box
    rows = _areas(pixels, size[1], top, bottom)
    return _areas(rows.swapaxes(0, 1), size[0], left, right).swapaxes(0, 1)


def _mean(values: np.ndarray, origin: int) -> np.ndarray:
    from scipy.ndimage import uniform_filter
    return uniform_filter(values, size=2, axes=(0, 1), origin=origin, mode="nearest")


def _contrast(base: np.ndarray, coverage: np.ndarray, second: np.ndarray, joint: bool) -> np.ndarray:
    """Adapt Öztireli & Gross (2015), eq. 8, to alpha-weighted 2 by 2 patches."""
    weight = np.maximum(_mean(coverage, 0), 1e-6)
    mean = _mean(base * coverage, 0) / weight
    high = _mean(second, 0) / weight - mean * mean
    low = _mean(base * base * coverage, 0) / weight - mean * mean
    if joint:
        high = high.mean(axis=2, keepdims=True)
        low = low.mean(axis=2, keepdims=True)
    # Stabilize nearly flat regions, where there is no contrast to restore.
    eps = (0.03 * 255) ** 2
    gain = np.sqrt((np.maximum(high, 0) + eps) / (np.maximum(low, 0) + eps)) - 1
    return base * _mean(gain, -1) - _mean(mean * gain, -1)


class FrameSampler:
    """One set of source planes and one coverage mask, shared by every sampling phase."""

    def __init__(self, image: Image.Image, config: ScaleFramesConfig, *,
                 region: tuple[tuple[int, int], Box] | None = None):
        self.config = config
        if region is None:
            image, self.size, self.box = _canvas(image, config)
        else:
            self.size, self.box = region
        self.image = image if image.mode == "RGBA" else image.convert("RGBA")
        data = np.array(self.image, dtype=np.float32)
        rgb, alpha = data[..., :3], data[..., 3:]
        alpha /= 255
        if config.gamma != 1:
            rgb[:] = 255 * np.power(rgb / 255, config.gamma)
        if config.contrast != "none":
            data = np.concatenate((data, rgb * rgb * alpha), axis=2)
        data[..., :3] *= alpha
        self.source = data
        self.planes = ()
        self.pad = 0
        if config.resample != "area":
            self.filter = Image.Resampling[config.resample.upper()]
            self.planes = tuple(Image.fromarray(plane) for plane in np.moveaxis(data[..., :4], 2, 0))

        base, coverage = self._sample(self.box)
        self.coverage = coverage.clip(0, 1)
        self.alpha = (self.coverage * 255 >= config.threshold - 0.5).astype(np.uint8) * 255
        self.base = base
        self.ink = self.coverage ** config.edge_ink if config.edge_ink else None
        self.sharpen = ImageFilter.UnsharpMask(1, config.sharpen, 0) if config.sharpen else None

    def _moments(self, box: Box, window: Window | None) -> np.ndarray:
        if window is None:
            return area_average(self.source, self.size, box)
        # Restrict the integral to the requested cells. A face-sized focus should
        # not require traversing a full-resolution image for each of the 25 offsets.
        x0, y0, x1, y1 = window
        dx, dy = (box[2] - box[0]) / self.size[0], (box[3] - box[1]) / self.size[1]
        left, top = box[0] + x0 * dx, box[1] + y0 * dy
        right, bottom = box[0] + x1 * dx, box[1] + y1 * dy
        x, y = max(0, int(left)), max(0, int(top))
        pixels = self.source[y:math.ceil(bottom), x:math.ceil(right)]
        return area_average(pixels, (x1 - x0, y1 - y0), (left - x, top - y, right - x, bottom - y))

    def _sample(self, box: Box, window: Window | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.planes:
            # Keep Pillow's full grid. Rebasing a fractional box can move a nearest
            # sample to the other side of a tie, changing the winning phase.
            region = tuple(v + self.pad for v in box)
            sampled = np.stack([np.asarray(p.resize(self.size, self.filter, region)) for p in self.planes], 2)
            if window:
                x0, y0, x1, y1 = window
                sampled = sampled[y0:y1, x0:x1]
        else:
            sampled = self._moments(box, window)
        coverage = sampled[..., 3:4]
        color = sampled[..., :3] / np.maximum(coverage, 1e-6)
        if self.config.contrast != "none":
            # Contrast always measures the true area, including with a negative-lobed reconstruction filter.
            moments = self._moments(box, window) if self.planes else sampled
            weight = moments[..., 3:4]
            mean = moments[..., :3] / np.maximum(weight, 1e-6) if self.planes else color
            color += _contrast(mean, weight, moments[..., 4:], self.config.contrast == "joint")
        if self.config.gamma != 1:
            color = 255 * np.power(color.clip(0, 255) / 255, 1 / self.config.gamma)
        return color, coverage

    def render(self, phase: Phase = (0, 0), focus: Window | None = None) -> Image.Image:
        window = None
        key = Ellipsis
        if focus:
            # One output pixel for contrast and three passes for Pillow's radius-one blur.
            pad = (3 if self.sharpen else 0) + (self.config.contrast != "none")
            x0, y0 = max(0, focus[0] - pad), max(0, focus[1] - pad)
            x1, y1 = min(self.size[0], focus[2] + pad), min(self.size[1], focus[3] + pad)
            window = (x0, y0, x1, y1)
            key = np.s_[y0:y1, x0:x1]
        color = self.base[key]
        if phase != (0, 0):
            if self.planes and not self.pad:
                # Pillow requires an in-bounds box. Only displaced samples need the extra border.
                self.pad = math.ceil(max(self.image.width / self.size[0], self.image.height / self.size[1]) / 2)
                padded = np.pad(self.source[..., :4], ((self.pad, self.pad), (self.pad, self.pad), (0, 0)))
                self.planes = tuple(Image.fromarray(plane) for plane in np.moveaxis(padded, 2, 0))
            left, top, right, bottom = self.box
            dx, dy = phase[0] * (right - left) / self.size[0], phase[1] * (bottom - top) / self.size[1]
            moved, opacity = self._sample((left + dx, top + dy, right + dx, bottom + dy), window)
            # Moving a sample near transparency would also move the outline. Keep its centered color.
            color = np.where((self.coverage[key] >= 0.999) & (opacity >= 0.999), moved, color)
        if self.ink is not None:
            color = color * self.ink[key]
        rgba = np.empty((*color.shape[:2], 4), dtype=np.uint8)
        rgba[..., :3] = np.clip(color + 0.5, 0, 255)
        rgba[..., 3:] = self.alpha[key]
        image = Image.fromarray(rgba)
        if self.sharpen:
            image = image.filter(self.sharpen)
        if focus and window != focus:
            image = image.crop((focus[0] - x0, focus[1] - y0, focus[2] - x0, focus[3] - y0))
        return image
