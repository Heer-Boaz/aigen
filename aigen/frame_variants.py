"""Rank registered animation takes and hand through the chosen files, including their palettes."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter

from aigen.animation_reports import cie_lab
from aigen.frame_refinement import neighbor_pairs
from aigen.frame_selection import best_path, motion_costs, path_cost, variant_settings, whole_costs
from aigen.image_io import frame_size, load_rgba
from aigen.workflow_graph import SelectVariantsConfig


def _appearance(path: str, size: tuple[int, int], interior: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separate local color from fine detail without sampling the transparent background."""
    image = load_rgba(path)
    if image.size != size:
        raise ValueError(f"{path} has size {image.size}. Fit all variants and the reference to {size} first")
    pixels = np.asarray(image)
    mask = pixels[..., 3] >= 128
    if interior:
        mask = binary_erosion(mask)
    lab = np.zeros((*mask.shape, 3), dtype=np.float32)
    lab[mask] = cie_lab(pixels[..., :3][mask])
    smooth = gaussian_filter(lab, 0.8, axes=(0, 1), radius=2, mode="constant")
    coverage = gaussian_filter(mask.astype(np.float32), 0.8, radius=2, mode="constant")
    smooth /= np.maximum(coverage[..., None], 1e-6)
    return mask, lab, smooth


def _isolation(mask: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """A pixel on a line has a similar neighbor, including diagonally. A speckle stands alone."""
    closest = np.full(mask.shape, np.inf, dtype=np.float32)
    for a, b, _ in neighbor_pairs(mask.shape, 1):
        delta = lab[a] - lab[b]
        distance = np.einsum("ijk,ijk->ij", delta, delta)
        distance[~(mask[a] & mask[b])] = np.inf
        np.minimum(closest[a], distance, out=closest[a])
        np.minimum(closest[b], distance, out=closest[b])
    closest[~mask] = 0
    return np.sqrt(np.minimum(closest, 100 ** 2))


def _pose(reference: str, choices: Sequence[str], size: tuple[int, int],
          focus: tuple[int, ...] | None, interior: bool):
    visible, lab, smooth = _appearance(reference, size, interior)
    weight = visible.astype(np.float32) / max(1, visible.sum().item())
    if focus:
        x0, y0, x1, y1 = focus
        local = weight[y0:y1, x0:x1]
        share = local.sum()
        if share:
            weight *= 0.5
            # Retain this region's share of the whole subject and add the focus half.
            local *= 1 + 1 / share
    roots = np.sqrt(weight[..., None])
    residuals = np.empty((len(choices), *lab.shape), dtype=np.float32)
    terms = np.empty((len(choices), 4))
    for i, path in enumerate(choices):
        mask, color, mean = _appearance(path, size, interior)
        # Compare actual color and fine structure separately. Only the first drives temporal selection.
        residual = residuals[i]
        np.subtract(mean, smooth, out=residual)
        fine = ((color - lab) - residual) * roots
        residual *= roots
        shape = 100 * np.count_nonzero(mask ^ visible) / max(1, np.count_nonzero(mask | visible))
        terms[i] = (np.linalg.norm(residual), np.linalg.norm(fine), (weight * _isolation(mask, color)).sum(), shape)
    return terms, residuals.reshape(len(choices), -1)


def select_variants(reference: Sequence[str], variants: Sequence[Sequence[str]],
                    config: SelectVariantsConfig) -> tuple[tuple[Path, ...], dict]:
    """Use one score per pose and a transition matrix between consecutive poses. Lower is better."""
    count, n = len(reference), len(variants)
    names, pins, focus = variant_settings(config, n, count)
    if any(len(v) != count for v in variants):
        raise ValueError(f"Each variant needs the same {count} poses as the reference")
    size = frame_size(reference[0])
    if focus and (focus[2] > size[0] or focus[3] > size[1]):
        raise ValueError(f"Focus {focus} extends beyond the frame {size}")

    terms = np.empty((count, n, 4))
    links = []
    switch = (1 - np.eye(n)) * config.switch_cost
    previous = first = None
    for i, row in enumerate(zip(*variants, strict=True)):
        terms[i], current = _pose(reference[i], row, size, focus, config.ignore_outline)
        if previous is not None:
            links.append(np.sqrt(motion_costs(previous, current)) * config.stability + switch)
        elif config.mode == "loop":
            first = current
        previous = current
    if first is not None and count > 1:
        links.append(np.sqrt(motion_costs(previous, first)) * config.stability + switch)

    weights = {"color": 1.0, "detail": config.detail, "grain": config.grain, "silhouette": 1.0}
    spatial = terms @ np.array(list(weights.values()))
    totals = whole_costs(spatial, links)
    costs = spatial.copy() if pins else spatial
    for row, col in pins.items():
        value = costs[row, col]
        costs[row] = np.inf
        costs[row, col] = value
    path = best_path(costs, links, config.mode)
    records = []
    for i, col in enumerate(path):
        transition = links[i][col, path[(i + 1) % count]] if i < len(links) else 0
        records.append({
            "frame": i + 1, "selected": names[col], "variant": int(col + 1), "pinned": i in pins,
            "local_best": names[spatial[i].argmin()], "to_next": float(transition),
            "scores": {name: dict(zip(weights, row.tolist()), spatial=float(spatial[i, j]))
                       for j, (name, row) in enumerate(zip(names, terms[i]))},
        })
    return tuple(Path(variants[col][i]) for i, col in enumerate(path)), {
        "mode": config.mode, "names": names, "best_whole": names[totals.argmin()],
        "weights": weights, "focus": focus, "ignore_outline": config.ignore_outline,
        "stability": config.stability, "switch_cost": config.switch_cost,
        "whole_scores": dict(zip(names, (totals / count).tolist())),
        "selected_score": path_cost(path, costs, links) / count, "frames": records,
    }
