import numpy as np
from PIL import Image

from aigen.image_io import fit_image_canvas, image_alpha


def color_transfer(source: Image.Image, target: Image.Image, *, sigma: float, strength: float) -> Image.Image:
    import cv2

    if strength == 0:
        return target
    reference = fit_image_canvas(source, target.size, "stretch", stretch_resample=Image.Resampling.LANCZOS)
    alpha = image_alpha(target)
    weights = image_alpha(reference)
    if weights is None:
        weights = alpha
    pixels = np.asarray(target.convert("RGB") if target.mode != "RGB" else target)
    rgb = reference if reference.mode == "RGB" else reference.convert("RGB")
    delta = cv2.subtract(np.asarray(rgb), pixels, dtype=cv2.CV_32F)
    # Normalize by visible coverage so hidden RGB cannot tint nearby edges.
    if weights is not None:
        coverage = np.asarray(weights, dtype=np.float32)
        if alpha is not None and weights is not alpha:
            np.minimum(coverage, np.asarray(alpha), out=coverage)
        delta *= coverage[:, :, None]
        cv2.GaussianBlur(coverage, (0, 0), sigma, dst=coverage, borderType=cv2.BORDER_REPLICATE)
    cv2.GaussianBlur(delta, (0, 0), sigma, dst=delta, borderType=cv2.BORDER_REPLICATE)
    if weights is not None:
        np.divide(delta, coverage[:, :, None], out=delta, where=coverage[:, :, None] > 0)
    result = Image.fromarray(cv2.addWeighted(pixels, 1, delta, strength, 0, dtype=cv2.CV_8U))
    if alpha is not None:
        result.putalpha(alpha)
    return result


def apply_alpha_threshold(image: Image.Image, threshold: int) -> Image.Image:
    """Binarize the decoded input's alpha in place, expanding keyed transparency first."""
    if "transparency" in image.info or image.mode == "PA":
        image = image.convert("RGBA")
    alpha = image_alpha(image)
    if alpha is not None:
        image.putalpha(alpha.point([0] * threshold + [255] * (256 - threshold)))
    return image


def reduce_palette(image: Image.Image, colors: int) -> Image.Image:
    alpha = image_alpha(image)
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    if alpha is None:
        return rgb.quantize(colors=colors).convert("RGB")
    if alpha.getextrema()[0] > 0:
        result = rgb.quantize(colors=colors).convert("RGB")
        result.putalpha(alpha)
        return result
    visible = np.asarray(alpha) != 0
    pixels = np.asarray(rgb)[visible]
    if not len(pixels):
        return image
    strip = Image.fromarray(pixels[None, :, :])
    reduced = strip.quantize(colors=colors).convert("RGB")
    output = np.zeros((*visible.shape, 3), dtype=np.uint8)
    output[visible] = np.asarray(reduced)[0]
    result = Image.fromarray(output)
    result.putalpha(alpha)
    return result
