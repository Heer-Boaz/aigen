"""An eight-connected seam in the shared pixels of two drawings. Coordinates belong to A."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import maximum_filter

from aigen.image_dimensions import Box, Point, intersection, parse_point
from aigen.image_io import rgba_region
from aigen.sprite_sheets import parse_rectangle, polygon_mask
from aigen.workflow_graph import OptimalSeamConfig


@dataclass(frozen=True)
class SeamPlan:
    offset_x: int
    offset_y: int
    window: Box | None
    keep: str
    start: Point | None
    end: Point | None
    contour: tuple[Point, ...]
    result: str
    tolerance: float
    step_cost: float
    neighbor_weight: float


def plan_seam(config: OptimalSeamConfig) -> SeamPlan:
    numbers = map(int, config.contour.split())
    try:
        contour = tuple(zip(numbers, numbers, strict=True))
    except ValueError:
        raise ValueError("Contour needs pairs of whole numbers x y") from None
    if config.keep.endswith("-contour") != bool(contour):
        raise ValueError("For a fixed contour, choose horizontal-contour or vertical-contour and enter its return points")
    start = parse_point(config.start, "Start") if config.start.strip() else None
    end = parse_point(config.end, "End") if config.end.strip() else None
    return SeamPlan(config.offset_x, config.offset_y, parse_rectangle(config.window, "Window"), config.keep,
                    start, end, contour, config.result,
                    config.tolerance, config.step_cost, config.neighbor_weight)


def _pixel_difference(a: Image.Image, b: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    # Hidden RGB must influence neither a path nor the cost of a neighboring pixel.
    first, second = np.array(a, dtype=np.float32), np.array(b, dtype=np.float32)
    invalid = (first[..., 3] == 0) | (second[..., 3] == 0)
    for pixels in (first, second):
        pixels[..., :3] *= pixels[..., 3:] / 255
    first -= second
    return np.einsum("ijk,ijk->ij", first, first), invalid


def _cost(a: Image.Image, b: Image.Image, plan: SeamPlan) -> np.ndarray:
    cost, invalid = _pixel_difference(a, b)
    if plan.neighbor_weight:
        # Filter Euclidean distances first, then square both terms at the same precision.
        np.sqrt(cost, out=cost)
        cost[invalid] = 0
        neighborhood = maximum_filter(cost, size=3)
        np.square(cost, out=cost)
        np.square(neighborhood, out=neighborhood)
        neighborhood *= plan.neighbor_weight
        cost += plan.step_cost
        cost += neighborhood
    else:
        cost += plan.step_cost
    cost[invalid] = np.inf
    return cost


def _trace(cost: np.ndarray, box: Box, plan: SeamPlan) -> tuple[list[Point], list[Point], float]:
    from skimage.graph import MCP_Geometric
    from skimage.measure import approximate_polygon

    left, top, right, bottom = box
    vertical = plan.keep in ("left", "right", "vertical-contour")
    h, w = cost.shape
    if (h if vertical else w) < 2:
        raise ValueError("The search window needs at least two pixels along the seam")

    def candidates(point: Point | None, last: bool) -> list[Point]:
        label = "End" if last else "Start"
        if point is not None:
            x, y = point
            if not (left <= x < right and top <= y < bottom):
                raise ValueError(f"{label} {point} is outside search window {box}")
            row, col = y - top, x - left
            if not np.isfinite(cost[row, col]):
                raise ValueError(f"{label} {point} is transparent in at least one source")
            return [(row, col)]
        if vertical:
            row = h - 1 if last else 0
            points = [(row, int(x)) for x in np.flatnonzero(np.isfinite(cost[row]))]
        else:
            col = w - 1 if last else 0
            points = [(int(y), col) for y in np.flatnonzero(np.isfinite(cost[:, col]))]
        if not points:
            raise ValueError(f"{label} edge has no pixels visible in both drawings")
        return points

    starts = candidates(plan.start, False)
    ends = candidates(plan.end, True)
    search = MCP_Geometric(cost)
    totals, _ = search.find_costs(starts, ends)
    # Candidates are in scan order, so equal costs choose the uppermost or leftmost exit.
    end = min(ends, key=totals.__getitem__)
    if not np.isfinite(totals[end]):
        raise ValueError("No connected seam reaches the end through pixels visible in both drawings")
    path = [(int(x) + left, int(y) + top) for y, x in search.traceback(end)]
    if len(path) < 2:
        raise ValueError("The start and end of the seam coincide")
    line = path
    if plan.tolerance:
        simplified = approximate_polygon(np.asarray(path), tolerance=plan.tolerance)
        line = [tuple(point) for point in simplified.tolist()]
        if len(line) < len(path) and not np.isfinite(cost).all():
            mask = Image.new("1", (w, h))
            ImageDraw.Draw(mask).line([(x - left, y - top) for x, y in line], fill=1)
            if not np.isfinite(cost[np.asarray(mask)]).all():
                raise ValueError("The simplified seam crosses transparency. Lower tolerance or use 0 for the raw path")
    return path, line, float(totals[end])


def _selection(line: list[Point], box: Box, size: Point, plan: SeamPlan) -> tuple[Box, Image.Image]:
    if plan.contour:
        if any(not (0 <= x < size[0] and 0 <= y < size[1]) for x, y in plan.contour):
            raise ValueError(f"Contour points must lie inside A ({size[0]} × {size[1]})")
        area = (0, 0, *size)
        return area, polygon_mask(area, [*line, *plan.contour])
    left, top, right, bottom = box
    right -= 1
    bottom -= 1
    # Fixed endpoints inside the window extend straight out to the two crossing edges.
    if plan.keep in ("top", "bottom"):
        edge = top if plan.keep == "top" else bottom
        tail = [(right, line[-1][1]), (right, edge), (left, edge), (left, line[0][1])]
    else:
        edge = left if plan.keep == "left" else right
        tail = [(line[-1][0], bottom), (edge, bottom), (edge, top), (line[0][0], top)]
    return box, polygon_mask(box, line + tail)


def optimal_seam(a: Image.Image, b: Image.Image, plan: SeamPlan) -> tuple[Image.Image, Image.Image, dict]:
    """Return original RGBA samples, a separate local inspection crop, and a path in A coordinates."""
    dx, dy = plan.offset_x, plan.offset_y
    overlap = intersection((0, 0, *a.size), (dx, dy, dx + b.width, dy + b.height))
    if overlap is None:
        raise ValueError("The two images do not overlap at the specified offset")
    window = plan.window or overlap
    if intersection(window, overlap) != window:
        raise ValueError(f"Search window {window} must lie in the overlap {overlap} in A coordinates")
    left, top, right, bottom = window
    first = rgba_region(a, window)
    second = rgba_region(b, (left - dx, top - dy, right - dx, bottom - dy))
    path, line, total = _trace(_cost(first, second, plan), window, plan)
    area, mask = _selection(line, window, a.size, plan)
    local = mask if area == window else mask.crop(window)
    preview = Image.composite(first, second, local)
    if plan.result == "cutout":
        output = Image.new("RGBA", a.size)
        output.paste(first if area == window else rgba_region(a, area), area, mask)
    elif area == window and window == (0, 0, *a.size):
        output = preview.copy()
    else:
        output = a.copy() if a.mode == "RGBA" else a.convert("RGBA")
        if not plan.contour:
            output.paste(preview, window)
        else:
            left, top, right, bottom = overlap
            target = rgba_region(b, (left - dx, top - dy, right - dx, bottom - dy))
            output.paste(target, overlap, ImageOps.invert(mask.crop(overlap)))
    ImageDraw.Draw(preview).line([(x - left, y - top) for x, y in line], fill="#ff3269")
    report = {"window": window, "offset": (dx, dy), "start": path[0], "end": path[-1],
              "cost": total, "path": path, "simplified": line}
    return output, preview, report
