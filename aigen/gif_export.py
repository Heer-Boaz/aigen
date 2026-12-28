"""Stream timed sprite sequences to one GIF, in connection order."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import GifImagePlugin, Image, ImageColor

from aigen.artifact_actions import atomic_export
from aigen.image_io import frame_size, open_image
from aigen.media_timing import merge_timelines
from aigen.workflow_artifacts import ImageSequenceArtifact


def _schedule(tracks: Sequence[ImageSequenceArtifact]) -> Iterator[tuple[int, tuple[int, ...]]]:
    moving = {}
    for lane, track in enumerate(tracks):
        if track.frame_sha256s is None:
            raise ValueError("frame sequence has no recorded checksums")
        if len(track.paths) > 1:
            if track.timeline is None or len(track.timeline.pts) != len(track.paths):
                raise ValueError("A GIF needs timed frames. Use Time frames before export")
            moving[lane] = track.timeline
    if not moving:
        raise ValueError("A GIF needs an animation of at least two timed frames")

    rate, end, changes = merge_timelines(moving)
    total = max(2, round(Fraction(end * 100, rate)))
    indices = [0] * len(tracks)
    start = 0
    for at, lane, index in changes:
        tick = round(Fraction(at * 100, rate))
        if tick > start:
            # Players commonly hold delays below 20 ms for 100 ms. Combine
            # very close changes without accumulating timing error.
            boundary = max(start + 2, tick)
            if boundary > total - 2:
                break
            yield boundary - start, tuple(indices)
            start = boundary
        indices[lane] = index
    yield total - start, tuple(indices)


def _indexed(canvas: Image.Image) -> Image.Image:
    if canvas.mode == "RGB":
        return canvas.quantize(256, dither=Image.Dither.NONE)
    # Quantize only visible colors. Transparent pixels must not take a
    # palette slot from a sprite with 255 colors, including opaque black.
    pixels = np.asarray(canvas)
    visible = pixels[..., 3] >= 128
    indices = np.zeros(visible.shape, dtype=np.uint8)
    palette = b"\0\0\0"
    if visible.any():
        rgb = Image.fromarray(pixels[visible, :3][None])
        colors = rgb.quantize(255, dither=Image.Dither.NONE)
        indices[visible] = np.asarray(colors)[0] + 1
        palette += colors.palette.palette
    result = Image.fromarray(indices)
    result.putpalette(palette)
    return result


def export_gif(tracks: Sequence[ImageSequenceArtifact], destination: Path, *, scale: int = 1,
               background: str = "transparent", plays: int = 0, replace: bool = False) -> Path:
    """Keep only the current canvas and one encoded frame in memory."""
    color = None if background == "transparent" else ImageColor.getrgb(background)
    if color is not None and len(color) != 3:
        raise ValueError("Use an opaque GIF background color or transparent")
    sizes = [frame_size(track.paths[0], upright=False) for track in tracks]
    width, height = sum(w for w, _ in sizes), max(h for _, h in sizes)
    if max(width, height) * scale > 65535:
        raise ValueError("GIF dimensions cannot exceed 65535 pixels. Reduce the scale or frame size")
    canvas = Image.new("RGBA" if color is None else "RGB", (width, height), color)
    previous = [-1] * len(tracks)
    global_palette = None
    with atomic_export(destination, replace=replace) as output:
        for delay, indices in _schedule(tracks):
            x = 0
            for lane, index in enumerate(indices):
                w, h = sizes[lane]
                if index != previous[lane]:
                    track = tracks[lane]
                    box = (x, height - h, x + w, height)
                    with open_image(Path(track.paths[index]), expected_sha256=track.frame_sha256s[index]) as source:
                        if source.size != (w, h):
                            raise ValueError("Each GIF animation needs one canvas size. Use Fit frames before export")
                        rgba = source if source.mode == "RGBA" else source.convert("RGBA")
                        if color is None:
                            canvas.paste(rgba, box)
                        else:
                            canvas.paste(color, box)
                            canvas.paste(rgba, box, rgba)
                    previous[lane] = index
                x += w
            indexed = _indexed(canvas)
            if scale != 1:
                indexed = indexed.resize((width * scale, height * scale), Image.Resampling.NEAREST)
            if global_palette is None:
                # The GIF loop extension counts repeats after the first play.
                header = {"duration": delay * 10}
                if plays != 1:
                    header["loop"] = max(0, plays - 1)
                global_palette = indexed.palette.palette
                output.writelines(GifImagePlugin.getheader(indexed, info=header)[0])
            if delay > 65535:
                raise ValueError("A GIF frame cannot last longer than 655.35 seconds")
            output.writelines(GifImagePlugin.getdata(
                indexed, duration=delay * 10, disposal=2 if color is None else 1,
                transparency=0 if color is None else None, include_color_table=indexed.palette.palette != global_palette,
            ))
        output.write(b";")
    return destination
