"""Choose interior sample locations for one animation without moving its silhouettes."""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from aigen.frame_finishing import FramePalette
from aigen.frame_resampling import FrameSampler, area_average
from aigen.frame_selection import best_path, motion_costs, path_cost, whole_costs
from aigen.sprite_sheets import parse_rectangle
from aigen.workflow_graph import ScaleFramesConfig


# Prefer the centered grid on ties. Offsets are fractions of a destination pixel.
_STEPS = 5
_MARGIN = _STEPS // 2
_SHIFTS = sorted(((x, y) for y in range(-_MARGIN, _MARGIN + 1) for x in range(-_MARGIN, _MARGIN + 1)),
                 key=lambda pair: pair[0] ** 2 + pair[1] ** 2)
_PHASES = [(x / _STEPS, y / _STEPS) for x, y in _SHIFTS]


def _cell_statistics(sampler: FrameSampler, rect: tuple[int, ...]) -> np.ndarray:
    """Mean RGB and sum of channel variances of the source under every candidate pixel."""
    x0, y0, x1, y1 = rect
    left, top, right, bottom = sampler.box
    w, h = sampler.size
    dx, dy = (right - left) / w, (bottom - top) / h
    pad = _MARGIN / _STEPS
    box = (left + (x0 - pad) * dx, top + (y0 - pad) * dy,
           left + (x1 + pad) * dx, top + (y1 + pad) * dy)
    size = ((x1 - x0) * _STEPS + 2 * _MARGIN, (y1 - y0) * _STEPS + 2 * _MARGIN)
    # Integrate the focus rectangle once. Sliding windows of subcells now cover all 25 grids.
    x, y = max(0, int(box[0])), max(0, int(box[1]))
    rgba = np.asarray(sampler.image)[y:int(box[3]) + 1, x:int(box[2]) + 1].astype(np.float32)
    rgb, alpha = rgba[..., :3], rgba[..., 3:]
    alpha /= 255
    energy = np.einsum("ijk,ijk->ij", rgb, rgb)[..., None]
    rgb *= alpha
    data = np.concatenate((rgba, energy * alpha), axis=2)
    subcells = area_average(data, size, (box[0] - x, box[1] - y, box[2] - x, box[3] - y))
    uniform_filter(subcells, _STEPS, axes=(0, 1), output=subcells)
    cells = subcells[_MARGIN:-_MARGIN, _MARGIN:-_MARGIN]
    weight = np.maximum(cells[..., 3:4], 1e-6)
    cells[..., :3] /= weight
    cells[..., 4] /= weight[..., 0]
    cells[..., 4] -= np.einsum("ijk,ijk->ij", cells[..., :3], cells[..., :3])
    return cells


def _scores(sampler: FrameSampler, rect: tuple[int, ...], palette: FramePalette | None):
    x0, y0, x1, y1 = rect
    if x1 > sampler.size[0] or y1 > sampler.size[1]:
        raise ValueError(f"Focus {rect} extends beyond the scaled frame {sampler.size}")
    stats = _cell_statistics(sampler, rect)
    centered = stats[_MARGIN::_STEPS, _MARGIN::_STEPS]
    interior = sampler.coverage[y0:y1, x0:x1, 0] >= 0.999
    residuals = np.empty((len(_PHASES), y1 - y0, x1 - x0, 3), dtype=np.float32)
    costs = np.empty(len(_PHASES), dtype=np.float64)
    window = rect if rect != (0, 0, *sampler.size) else None
    for i, (sx, sy) in enumerate(_SHIFTS):
        cells = stats[_MARGIN + sy::_STEPS, _MARGIN + sx::_STEPS]
        sample = sampler.render(_PHASES[i], window)
        if palette:
            sample = palette.apply(sample).convert("RGB")
        actual = np.asarray(sample)[..., :3]
        # MSE of replacing the pixels in a cell with one actual game color.
        target = np.where(cells[..., 3:4] >= 0.999, cells, centered)
        error = actual - target[..., :3]
        loss = target[..., 4] + np.einsum("ijk,ijk->ij", error, error)
        costs[i] = loss.sum(where=interior, dtype=np.float64)
        residuals[i] = (actual - centered[..., :3]) * interior[..., None]
    return costs, residuals.reshape(len(_PHASES), -1)


def align_frames(frames: Iterable[Image.Image], configs: Sequence[ScaleFramesConfig], palette: FramePalette | None):
    config = configs[0]
    focus = parse_rectangle(config.focus, "Focus")
    costs, links = [], []
    previous = first = last_rect = None
    for frame, settings in zip(frames, configs, strict=True):
        sampler = FrameSampler(frame, settings)
        rect = focus or (0, 0, *sampler.size)
        if last_rect and rect != last_rect:
            raise ValueError("Use Fit frames or choose a common Focus rectangle before aligning different sizes")
        spatial, current = _scores(sampler, rect, palette)
        costs.append(spatial)
        if previous is not None:
            links.append(motion_costs(previous, current))
        elif config.grid == "loop":
            first = current
        previous, last_rect = current, rect
    if first is not None and len(costs) > 1:
        links.append(motion_costs(previous, first))
    costs = np.array(costs)
    path = best_path(costs, links, config.grid)
    phases = [_PHASES[i] for i in path]
    return phases, {"grid": config.grid, "phase_xy": phases, "fixed_cost": float(whole_costs(costs, links)[0]),
                    "selected_cost": path_cost(path, costs, links)}
