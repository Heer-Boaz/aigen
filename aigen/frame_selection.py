"""Optimal paths through per-frame alternatives and the cost of switching between them."""
from __future__ import annotations

import numpy as np

from aigen.frame_finishing import numbered_lines
from aigen.sprite_sheets import parse_areas
from aigen.workflow_graph import SelectVariantsConfig


def parse_focus(text: str) -> tuple[int, ...] | None:
    if not text.strip():
        return None
    areas = parse_areas(text)
    if len(areas) != 1 or len(areas[0]) != 4:
        raise ValueError("Focus is one rectangle: left top right bottom in output pixels")
    return areas[0]


def variant_settings(config: SelectVariantsConfig, columns: int, count: int | None = None):
    """Resolve labels and one-based picks in input order before any model needs to run."""
    names = [name.strip() for name in config.names.splitlines() if name.strip()]
    if not names:
        names = [str(i + 1) for i in range(columns)]
    if len(names) != columns or len(set(names)) != columns:
        raise ValueError(f"Supply {columns} distinct variant names in connection order, or leave Names empty")
    pins = {}
    for number, values in numbered_lines(config.pins, count).items():
        if len(values) != 1 or not values[0].isdecimal() or not 1 <= int(values[0]) <= columns:
            raise ValueError(f"Pin frame {number} to one variant number between 1 and {columns}")
        pins[number - 1] = int(values[0]) - 1
    if config.mode == "shared" and len(set(pins.values())) > 1:
        raise ValueError("Shared selects one variant. Pin a single variant or use sequence or loop")
    return names, pins, parse_focus(config.focus)


def whole_costs(costs: np.ndarray, links: list[np.ndarray]) -> np.ndarray:
    totals = costs.sum(axis=0)
    for link in links:
        totals += link.diagonal()
    return totals


def path_cost(path: np.ndarray, costs: np.ndarray, links: list[np.ndarray]) -> float:
    return float(costs[np.arange(len(path)), path].sum() + sum(
        link[path[i], path[(i + 1) % len(path)]] for i, link in enumerate(links)))


def motion_costs(prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
    """Penalize added flicker. Subtract the source motion before comparing colors."""
    a = np.einsum("ij,ij->i", prev, prev)
    b = np.einsum("ij,ij->i", curr, curr)
    # Each frame participates in two transitions, each with errors from two frames.
    return np.maximum(a[:, None] + b - 2 * (prev @ curr.T), 0) * 0.25


def best_path(costs: np.ndarray, links: list[np.ndarray], mode: str) -> np.ndarray:
    """Minimize per-frame loss plus transition loss, with an optional closing edge."""
    frames, n = costs.shape
    if frames == 1:
        return costs.argmin(axis=1)
    if mode == "shared":
        score = whole_costs(costs, links)
        return np.full(frames, score.argmin())
    # In a loop, keep one row per possible first sample until the closing transition is known.
    score = costs[0:1]
    if mode == "loop":
        score = np.full((n, n), np.inf)
        np.fill_diagonal(score, costs[0])
    back = np.empty((frames - 1, *score.shape), dtype=np.intp)
    for frame in range(1, frames):
        choices = score[:, :, None] + links[frame - 1]
        choices.argmin(axis=1, out=back[frame - 1])
        score = choices.min(axis=1) + costs[frame]
    if mode == "loop":
        score += links[-1].T
    start, last = np.unravel_index(score.argmin(), score.shape)
    path = np.empty(frames, dtype=np.intp)
    path[-1] = last
    for i in reversed(range(frames - 1)):
        path[i] = back[i, start, path[i + 1]]
    return path
