"""Bring drawn animation frames to the size, colors and palette of a game."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


@dataclass(frozen=True)
class PartPlacement:
    x: float
    y: float
    angle: float
    behind: bool
    mirror: bool
    # What stays over the part: circles (x, y, radius) and boxes (left, top, right, bottom).
    over: tuple[tuple[float, ...], ...] = ()
    # The point of the part that comes at x y, from the top left of its picture. Without it that is the middle.
    at: tuple[float, float] | None = None


def numbered_lines(text: str, frames: int | None = None) -> dict[int, list[str]]:
    """The words of each line, by the frame number in front of them. `1-4` in front gives those frames the same words."""
    lines: dict[int, list[str]] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        numbers, *values = line.split()
        first, last = _frame_range(numbers) or (0, 0)
        if not 1 <= first <= last:
            raise ValueError(f"{line!r} must start with a frame number, counted from 1, or with a range such as 1-4")
        for frame in range(first, last + 1):
            if frame in lines:
                raise ValueError(f"Frame {frame} is listed twice")
            if frames is not None and frame > frames:
                raise ValueError(f"Frame {frame} is listed, but there are {frames} frames")
            lines[frame] = values
    return lines


def _frame_range(text: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", text)
    return match and (int(match[1]), int(match[2] or match[1]))


def parse_offsets(text: str, frames: int | None = None) -> dict[int, tuple[int, int]]:
    """Lines of `frame x y`, in pixels to the right and down."""
    offsets = {}
    for frame, values in numbered_lines(text, frames).items():
        try:
            x, y = map(int, values)
        except ValueError:
            raise ValueError(f"Frame {frame} needs two whole numbers: x y") from None
        offsets[frame] = x, y
    return offsets


def parse_placements(text: str, frames: int | None = None) -> dict[int, PartPlacement]:
    """Lines of `frame x y [angle] [behind] [mirror] [at x y] [over x y radius] [over left top right bottom]`."""
    placements = {}
    for frame, values in numbered_lines(text, frames).items():
        words = {value for value in values if value in ("behind", "mirror")}
        groups: list[tuple[str, list[float]]] = [("place", [])]
        try:
            for value in values:
                if value in ("at", "over"):
                    groups.append((value, []))
                elif value not in words:
                    groups[-1][1].append(float(value))
            (_, place), *others = groups
            at = [numbers for word, numbers in others if word == "at"]
            over = tuple(tuple(numbers) for word, numbers in others if word == "over")
            if (len(place) not in (2, 3) or [len(point) for point in at] not in ([], [2]) or any(len(area) not in (3, 4) for area in over)
                    or not np.isfinite([number for _, numbers in groups for number in numbers]).all()):
                raise ValueError
        except ValueError:
            raise ValueError(f"Frame {frame} needs: x y [angle] [behind] [mirror] [at x y] [over x y radius]") from None
        point = (at[0][0], at[0][1]) if at else None
        placements[frame] = PartPlacement(*place, *[0] * (3 - len(place)), "behind" in words, "mirror" in words, over, point)
    return placements


def parse_holds(text: str, frames: int | None = None) -> tuple[int, ...]:
    """The ticks of each frame. A single number counts for every frame."""
    try:
        holds = tuple(map(int, text.replace(",", " ").split()))
    except ValueError:
        raise ValueError("Holds must be whole numbers") from None
    if not holds or min(holds) < 1:
        raise ValueError("Holds must be positive numbers")
    if frames is None or len(holds) == frames:
        return holds
    if len(holds) == 1:
        return holds * frames
    raise ValueError(f"There are {len(holds)} holds for {frames} frames")


def parse_picks(text: str, frames: int | None = None) -> tuple[int, ...]:
    """The numbers of the chosen frames, from numbers and ranges such as `1-4 8 1`. `1-48/4` takes every fourth."""
    picks: list[int] = []
    for item in text.replace(",", " ").split():
        frames_of, _, step = item.partition("/")
        ends = _frame_range(frames_of)
        if ends is None or "/" in item and not (step.isascii() and step.isdigit() and int(step)):
            raise ValueError(f"Not a frame or a range of frames: {item!r}")
        (first, last), step = ends, int(step or 1)
        picks.extend(range(first, last + 1, step) if first <= last else range(first, last - 1, -step))
    if not picks:
        raise ValueError("Choose at least one frame")
    wrong = next((number for number in picks if number < 1 or (frames is not None and number > frames)), None)
    if wrong is not None:
        raise ValueError(f"There is no frame {wrong}" + (f", there are {frames} frames" if frames is not None else ""))
    return tuple(picks)


def parse_turns(text: str, frames: int | None = None) -> dict[int, float]:
    """Lines of `frame angle`, in degrees counterclockwise."""
    turns = {}
    for frame, values in numbered_lines(text, frames).items():
        try:
            turns[frame], = map(float, values)
            if not math.isfinite(turns[frame]):
                raise ValueError
        except ValueError:
            raise ValueError(f"Frame {frame} needs one number: angle") from None
    return turns


def pivot_point(size: tuple[int, int], pivot: str) -> tuple[int, int]:
    """The point that a game draws a frame by: the middle of its bottom edge or of the whole frame."""
    return size[0] // 2, size[1] if pivot == "bottom" else size[1] // 2


def scale_frame(image: Image.Image, factor: float, sharpen: int, threshold: int, pivot: str | None = None) -> Image.Image:
    """The `pivot` stays exactly between two pixels, at every size and factor."""
    if pivot is None:
        size = max(1, round(image.width * factor)), max(1, round(image.height * factor))
        return _averaged(image, size, (0, 0, *image.size), sharpen, threshold)
    x, y = pivot_point(image.size, pivot)
    half, rise = math.ceil((image.width - x) * factor), math.ceil(max(y, image.height - y) * factor)
    middle, above = math.ceil(half / factor), math.ceil(rise / factor)
    sides = 1 if pivot == "bottom" else 2
    around = Image.new("RGBA", (2 * middle, sides * above))
    around.paste(image, (middle - x, above - y))
    box = middle - half / factor, above - rise / factor, middle + half / factor, above + (sides - 1) * rise / factor
    return _averaged(around, (2 * half, sides * rise), box, sharpen, threshold)


def _averaged(image: Image.Image, size: tuple[int, int], box: tuple[float, float, float, float],
              sharpen: int, threshold: int) -> Image.Image:
    """Average whole areas, without color from transparent pixels, and keep a hard edge."""
    pixels = np.asarray(image.convert("RGBA"), dtype=np.float32)
    alpha = pixels[..., 3:] / 255
    planes = np.moveaxis(np.concatenate([pixels[..., :3] * alpha, alpha], 2), 2, 0)
    small = np.stack([np.asarray(Image.fromarray(plane).resize(size, Image.Resampling.BOX, box)) for plane in planes], 2)
    color = small[..., :3] / np.maximum(small[..., 3:], 1e-6)
    result = np.concatenate([color, np.where(small[..., 3:] * 255 >= threshold - 0.5, 255, 0)], 2)
    scaled = Image.fromarray(np.clip(result + 0.5, 0, 255).astype(np.uint8))
    return scaled.filter(ImageFilter.UnsharpMask(1, sharpen, 0)) if sharpen else scaled


def room_for(size: tuple[int, int], figure: Image.Image, x: int, y: int, pivot: str = "bottom") -> tuple[int, int, int]:
    """How much a frame has to grow on both sides, above and below to hold a figure at x y. The pivot stays in the middle.

    With the pivot at the bottom that edge is the floor: it cuts off what comes below."""
    left, top, right, bottom = figure.getchannel("A").getbbox() or (-x, -y, -x, -y)
    side, above = max(0, -x - left, x + right - size[0]), max(0, -y - top)
    if pivot == "bottom":
        return side, above, 0
    above = max(above, y + bottom - size[1])
    return side, above, above


def shift_frame(image: Image.Image, x: int, y: int, side: int = 0, above: int = 0, below: int = 0) -> Image.Image:
    image = image.convert("RGBA")
    result = Image.new("RGBA", (image.width + 2 * side, image.height + above + below))
    result.paste(image, (side + x, above + y))
    return result


def trim_reach(image: Image.Image, pivot: str) -> tuple[int, int]:
    """How far the figure goes sideways and up from the pivot, the middle of the bottom edge or of the frame."""
    box = image.convert("RGBA").getchannel("A").getbbox()
    if box is None:
        return 0, 0
    left, top, right, bottom = box
    x, y = pivot_point(image.size, pivot)
    return max(x - left, right - x), y - top if pivot == "bottom" else max(y - top, bottom - y)


def trim_frame(image: Image.Image, pivot: str, reach: tuple[int, int]) -> Image.Image:
    """Cut a frame at its reach, so that the pivot stays in the middle."""
    half, rise = reach
    if not half or not rise:
        raise ValueError("There are no visible pixels to trim to")
    x, y = pivot_point(image.size, pivot)
    return image.crop((x - half, y - rise, x + half, y + (0 if pivot == "bottom" else rise)))


def turn_reach(image: Image.Image) -> int:
    """How far the figure goes from the middle of its frame at any angle."""
    return math.ceil(math.hypot(*trim_reach(image, "center")))


def turn_frame(image: Image.Image, angle: float, reach: int) -> Image.Image:
    """Turned counterclockwise around its middle, which stays between the same pixels."""
    around = Image.new("RGBA", (2 * reach, 2 * reach))
    around.paste(image, (reach - image.width // 2, reach - image.height // 2))
    return around.rotate(angle, Image.Resampling.BICUBIC)


def _visible(image: Image.Image) -> np.ndarray:
    pixels = np.asarray(image if image.mode == "RGBA" else image.convert("RGBA"))
    return pixels[..., :3][pixels[..., 3] >= 128]


def match_frame_colors(measured: Image.Image, reference: Image.Image, strength: float) -> list[int]:
    """The lookup table that brings each color channel to the distribution of the reference.

    It is measured on one frame and serves the whole sequence, so that no color
    flickers when a pose shows more or less of something."""
    source, target = _visible(measured), _visible(reference)
    if not len(source) or not len(target):
        raise ValueError("The measured frame and the reference need visible pixels")
    steps = np.linspace(0, 100, 65)
    levels = np.arange(256)
    curves = [
        np.interp(levels, np.percentile(source[:, channel], steps), np.percentile(target[:, channel], steps))
        * strength + levels * (1 - strength) + 0.5
        for channel in range(3)
    ]
    return np.concatenate([*curves, levels]).clip(0, 255).astype(np.uint8).tolist()


def make_palette(images: Iterable[Image.Image], colors: int, bits: int) -> Image.Image:
    """One palette for the visible pixels of all images, as a picture of 16 colors a row."""
    pixels = np.concatenate([_visible(image) for image in images])
    if not len(pixels):
        raise ValueError("The images have no visible pixels")
    quantized = Image.fromarray(pixels[None]).quantize(
        colors, Image.Quantize.MEDIANCUT, kmeans=4, dither=Image.Dither.NONE)
    palette = np.array(quantized.getpalette()[:colors * 3], dtype=np.uint16).reshape(-1, 3)
    # What a machine with `bits` per channel shows: the high bits repeat in the low ones.
    levels = (palette * (2 ** bits - 1) + 127) // 255
    palette = sum((levels << (8 - bits)) >> shift for shift in range(0, 8, bits)).astype(np.uint8)
    palette = np.array(list(dict.fromkeys(map(tuple, palette.tolist()))), dtype=np.uint8)
    swatch = np.zeros((-(-len(palette) // 16), 16, 4), dtype=np.uint8)
    swatch.reshape(-1, 4)[:len(palette)] = np.insert(palette, 3, 255, axis=1)
    return Image.fromarray(swatch)


def palette_colors(image: Image.Image) -> list[tuple[int, int, int]]:
    """The different visible colors of a picture, in reading order."""
    colors = list(dict.fromkeys(map(tuple, _visible(image).tolist())))
    if not 0 < len(colors) <= 255:
        raise ValueError(f"A palette has 1 to 255 colors besides transparency; this picture has {len(colors)}")
    return colors


def apply_palette(image: Image.Image, colors: Sequence[tuple[int, int, int]]) -> Image.Image:
    """An indexed image with the nearest colors. Index 0 is transparent."""
    flat = [channel for color in colors for channel in color]
    palette = Image.new("P", (1, 1))
    # The rest repeats the first color, or black would be chosen where the palette has none.
    palette.putpalette(flat + list(colors[0]) * (256 - len(colors)))
    image = image.convert("RGBA")
    index = np.asarray(image.convert("RGB").quantize(palette=palette, dither=Image.Dither.NONE))
    index = np.where(index < len(colors), index, 0) + 1
    result = Image.fromarray(np.where(np.asarray(image)[..., 3] >= 128, index, 0).astype(np.uint8), "P")
    result.putpalette([0, 0, 0, *flat])
    result.info["transparency"] = 0
    return result


def turned_part(part: Image.Image, place: PartPlacement, factor: float, sharpen: int) -> Image.Image:
    """The part as it comes on a frame. It is turned at full size, before it is made smaller."""
    part = part.convert("RGBA")
    # Its middle is that of what can be seen, without a faint haze.
    box = part.getchannel("A").point(lambda alpha: 255 if alpha >= 128 else 0).getbbox()
    if box is None:
        raise ValueError("The part has no visible pixels")
    part = part.crop(box)
    x, y = (round(place.at[0]) - box[0], round(place.at[1]) - box[1]) if place.at else (0, 0)
    if place.mirror:
        part, x = ImageOps.mirror(part), part.width - x
    if place.at:
        # Between the same pixels at every angle, or the part would shiver while it turns.
        reach = math.hypot(max(x, part.width - x), max(y, part.height - y))
        half = math.ceil(reach * factor)
        middle = math.ceil(half / factor)
        around = Image.new("RGBA", (2 * middle, 2 * middle))
        around.paste(part, (middle - x, middle - y))
        near, far = middle - half / factor, middle + half / factor
        return _averaged(around.rotate(place.angle, Image.Resampling.BICUBIC), (2 * half, 2 * half),
                         (near, near, far, far), sharpen, 128)
    return scale_frame(part.rotate(place.angle, Image.Resampling.BICUBIC, expand=True), factor, sharpen, 128)


def part_corner(size: tuple[int, int], part: Image.Image, place: PartPlacement, pivot: str = "bottom") -> tuple[int, int]:
    """Places count from the pivot of the frame to the middle of the part.

    Halves round the same way on every canvas, and for a chosen point also at every size of the part."""
    x, y = pivot_point(size, pivot)
    if place.at:
        return x + round(place.x) - part.width // 2, y - round(place.y) - part.height // 2
    return x + round(place.x - part.width / 2), y + round(-place.y - part.height / 2)


def overlay_part(
    image: Image.Image, part: Image.Image, place: PartPlacement, room: tuple[int, int, int] = (0, 0, 0), pivot: str = "bottom",
) -> Image.Image:
    image = shift_frame(image, 0, 0, *room)
    layer = Image.new("RGBA", image.size)
    layer.paste(part, part_corner(image.size, part, place, pivot))
    if place.behind:
        return Image.alpha_composite(layer, image)
    result = Image.alpha_composite(image, layer)
    if place.over:
        mask = Image.new("L", image.size)
        draw = ImageDraw.Draw(mask)
        middle, floor = pivot_point(image.size, pivot)
        for area in place.over:
            if len(area) == 3:
                x, y, radius = middle + area[0], floor - area[1], area[2]
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
            else:
                left, right = sorted((middle + area[0], middle + area[2]))
                top, bottom = sorted((floor - area[1], floor - area[3]))
                draw.rectangle((left, top, right - 1, bottom - 1), fill=255)
        result = Image.alpha_composite(result, Image.composite(image, Image.new("RGBA", image.size), mask))
    return result
