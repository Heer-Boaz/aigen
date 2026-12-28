"""Stream changes on a shared clock, holding just the current view of each track."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

from PIL import Image

from aigen.animation_layout import AnimationLayout, Size
from aigen.image_io import open_image, resampling_pixels


def compose_frames(paths: Sequence[tuple[str, ...]], sizes: Sequence[Size], layout: AnimationLayout,
                   changes: Iterator[tuple[int, int, int]], end: int) -> Iterator[tuple[int, Image.Image]]:
    """Yield the end tick and a borrowed canvas. The consumer saves it before advancing."""
    targets = [(r - l, b - t) for l, t, r, b in layout.boxes]
    layers: list[Image.Image] = []
    canvas = layout.background if layout.cell_fill is not None else Image.new("RGB", layout.background.size)

    def update(lane: int, index: int) -> None:
        path = paths[lane][index]
        with open_image(Path(path)) as source:
            if source.size != sizes[lane]:
                raise ValueError(f"{path} changed canvas size. Use Fit frames before combining animations")
            pixels = resampling_pixels(source)
            if layout.cell_fill is not None:
                # Grid cells keep their original size. Write only the changed cell and release it.
                box = layout.boxes[lane]
                if canvas.mode == "RGB" and pixels.mode == "RGBA":
                    canvas.paste(layout.cell_fill, box)
                    canvas.paste(pixels, box, pixels)
                else:
                    canvas.paste(pixels, box)
                return
            if pixels.size != targets[lane]:
                pixels = pixels.resize(targets[lane], Image.Resampling.NEAREST)
            elif pixels is source:
                pixels = source.copy()
            if lane == len(layers):
                layers.append(pixels)
            else:
                layers[lane] = pixels

    def paint() -> None:
        # Wide transparent sprite canvases can overlap. Restore the labels and
        # composite the active layers in wire order, even after a sprite moves away.
        if layers:
            canvas.paste(layout.background)
            for layer, box in zip(layers, layout.boxes):
                canvas.paste(layer, box, layer if layer.mode == "RGBA" else None)

    for lane in range(len(paths)):
        update(lane, 0)
    tick = 0
    for at, lane, index in changes:
        if at != tick:
            paint()
            yield at, canvas
            tick = at
        update(lane, index)
    paint()
    yield end, canvas
