from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path

from PIL import Image, ImageOps

from aigen.image_dimensions import Box, size_within_bounds


IMAGE_EXTENSIONS = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"})


@contextmanager
def open_image(path: Path, *, expected_sha256: str | None = None,
               draft_size: tuple[int, int] | None = None) -> Iterator[Image.Image]:
    """Decode pixels in display orientation, retaining color mode and metadata."""
    with open(path, "rb") as stream:
        if expected_sha256 is not None:
            if file_digest(stream, "sha256").hexdigest() != expected_sha256:
                raise ValueError(f"Image contents changed since this result was recorded: {path}")
            stream.seek(0)
        with Image.open(stream) as image:
            if draft_size is not None:
                image.draft("RGB", draft_size)
            ImageOps.exif_transpose(image, in_place=True)
            yield image


def load_rgba(path: str | Path) -> Image.Image:
    with open_image(Path(path)) as image:
        return image.convert("RGBA")


def rgba_region(image: Image.Image, box: Box) -> Image.Image:
    """Resolve palette and color-key transparency only for the requested pixels."""
    if box != (0, 0, *image.size):
        image = image.crop(box)
    return image if image.mode == "RGBA" else image.convert("RGBA")


def oriented_image_size(image: Image.Image) -> tuple[int, int]:
    """Read display dimensions, including any EXIF orientation."""
    if image.getexif().get(274) in (5, 6, 7, 8):
        return image.height, image.width
    return image.size


def frame_size(path: str | Path, *, upright: bool = True) -> tuple[int, int]:
    """Skip EXIF for generated frames, where asking for it would decode the entire PNG."""
    with Image.open(path) as header:
        return header.size if upright else oriented_image_size(header)


def image_alpha(image: Image.Image) -> Image.Image | None:
    """Extract explicit alpha or PNG color-key/palette transparency."""
    if "A" in image.getbands():
        return image.getchannel("A")
    if "transparency" in image.info:
        with image.convert("RGBA") as rgba:
            return rgba.getchannel("A")
    return None


def load_thumbnail(path: Path, size: tuple[int, int], *, expected_sha256: str | None = None,
                   background: str | None = None) -> Image.Image:
    """Decode a display-only preview; never used for model conditioning."""
    with open_image(path, expected_sha256=expected_sha256, draft_size=size) as source:
        source.thumbnail(size, Image.Resampling.LANCZOS)
        if background is not None and (alpha := image_alpha(source)) is not None:
            canvas = Image.new("RGB", source.size, background)
            canvas.paste(source, mask=alpha)
            return canvas
        return source.convert("RGB")


def picture_on_white(path: Path) -> Image.Image:
    """A keyframe for a model that knows no transparency. Without this a cut-out figure would stand on black."""
    with open_image(path) as image:
        alpha = image_alpha(image)
        if alpha is None:
            return image.convert("RGB")
        canvas = Image.new("RGB", image.size, "white")
        canvas.paste(image.convert("RGB"), mask=alpha)
        return canvas


def resampling_pixels(image: Image.Image) -> Image.Image:
    """Resolve indexed colors and color keys before filtering or resizing."""
    if image.mode in ("RGB", "RGBA") and "transparency" not in image.info:
        return image
    return image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB")


def fit_image_canvas(
    image: Image.Image, size: tuple[int, int], mode: str, *,
    pad_color: str | None = "white", stretch_resample: Image.Resampling | None = None,
) -> Image.Image:
    """Fit an image to pixel bounds. A missing axis (0) always preserves aspect."""
    image = resampling_pixels(image)
    if image.size == size:
        return image
    if mode in ("fit", "pad") or 0 in size:
        fitted = size_within_bounds(*image.size, *size)
        if fitted != image.size:
            image = image.resize(fitted, Image.Resampling.LANCZOS)
        if mode != "pad" or fitted == size or 0 in size:
            return image
        canvas = Image.new("RGBA", size, 0) if pad_color is None else Image.new(image.mode, size, pad_color)
        canvas.paste(image, (round((size[0] - fitted[0]) / 2), round((size[1] - fitted[1]) / 2)))
        return canvas
    if mode == "crop":
        return ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)
    if mode == "stretch":
        return image.resize(size, stretch_resample)
    raise ValueError(f"unknown image canvas fit: {mode}")
