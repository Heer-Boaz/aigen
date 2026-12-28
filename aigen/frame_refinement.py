"""Filter a drawing along its own edges or along the edges of registered reference drawings."""
from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
from PIL import Image

from aigen.workflow_graph import RefineFramesConfig, TransferDetailsConfig


def neighbor_pairs(shape: tuple[int, int], radius: int) -> Iterator[tuple[tuple, tuple, int]]:
    """Opposing slices and squared distance for each offset in half a square neighborhood."""
    height, width = shape
    extent = min(radius, width - 1)
    for dy in range(min(radius + 1, height)):
        for dx in range(-extent if dy else 1, extent + 1):
            a = np.s_[:height - dy, max(0, -dx):width - max(0, dx)]
            b = np.s_[dy:, max(0, dx):width - max(0, -dx)]
            yield a, b, dx * dx + dy * dy


def _bilateral(rgb: np.ndarray, alpha: np.ndarray, guide: np.ndarray, radius: int, sigma: float) -> np.ndarray:
    """Joint bilateral filter. Visit each pixel pair once and give both ends their neighbor's contribution."""
    total = rgb * alpha[..., None]
    weights = alpha.copy()
    # Sigma is an RMS channel difference in the original 8-bit color space.
    color_scale = -0.5 / (3 * sigma ** 2)
    spatial_scale = -0.5 / radius ** 2
    for a, b, distance in neighbor_pairs(alpha.shape, radius):
        delta = guide[a] - guide[b]
        weight = np.einsum("ijk,ijk->ij", delta, delta)
        weight *= color_scale
        weight += distance * spatial_scale
        np.exp(weight, out=weight)
        for dst, src in ((a, b), (b, a)):
            contribution = weight * alpha[src]
            weights[dst] += contribution
            total[dst] += rgb[src] * contribution[..., None]
    return total / np.maximum(weights[..., None], 1e-6)


def refine_frame(frame: Image.Image, guides: Sequence[Image.Image], config: RefineFramesConfig) -> Image.Image:
    """Keep alpha and timing on the source. Never combine different moments of an animation."""
    data = np.asarray(frame)
    rgb = data[..., :3].astype(np.float32)
    samples = []
    for image in guides:
        if image.size != frame.size:
            raise ValueError(f"Guide {image.size} must share the source canvas {frame.size}")
        pixels = np.asarray(image)
        # A missing pixel in a generated guide has no authority over the source color.
        samples.append(np.where(pixels[..., 3:] > 0, pixels[..., :3], rgb))
    guide = rgb
    if samples:
        guide = samples[0] if len(samples) == 1 else np.median(samples, axis=0)
    if config.radius and config.mix < 1:
        alpha = data[..., 3].astype(np.float32) / 255
        rgb = _bilateral(rgb, alpha, guide, config.radius, config.sigma)
    if config.mix:
        rgb = guide if config.mix == 1 else rgb * (1 - config.mix) + guide * config.mix
    if config.ink:
        from scipy.ndimage import binary_erosion
        visible = data[..., 3] >= 128
        rgb[visible & ~binary_erosion(visible)] *= 1 - config.ink
    result = np.empty_like(data)
    result[..., :3] = np.clip(rgb + 0.5, 0, 255)
    result[..., 3] = data[..., 3]
    return Image.fromarray(result)


def _rms(colors: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("ijk,ijk->ij", colors, colors) / 3)


def transfer_details(frame: Image.Image, details: Image.Image, reference: Image.Image,
                     config: TransferDetailsConfig) -> tuple[Image.Image, int]:
    """Restore source-backed accents without averaging the two drawings or moving the outline."""
    from scipy.ndimage import binary_erosion, gaussian_filter

    if details.size != frame.size or reference.size != frame.size:
        raise ValueError(f"Details and reference must share the source canvas {frame.size}")
    base, donor, target = (np.asarray(im.convert("RGBA") if im.mode == "P" else im)
                           for im in (frame, details, reference))
    valid = (base[..., 3] >= 128) & (donor[..., 3] >= 128) & (target[..., 3] >= 128)
    coverage = gaussian_filter(valid.astype(np.float32), 1)[..., None].clip(1e-6)

    def separate(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rgb = pixels[..., :3].astype(np.float32)
        rgb[~valid] = 0
        low = gaussian_filter(rgb, 1, axes=(0, 1))
        low /= coverage
        return rgb, rgb - low

    source, high = separate(target)
    clean, lines = separate(base)
    fine, accents = separate(donor)
    # An isolated change needs support from its neighborhood. A flat color shift alone
    # should never stamp the donor's shading across a surface.
    gain = _rms(source - clean) - _rms(source - fine)
    gain += _rms(high - lines) - _rms(high - accents)
    gain[~valid] = 0
    strength = _rms(accents)
    selected = binary_erosion(valid) & (gain > 0) & (strength > config.threshold)
    selected &= np.any(clean != fine, axis=2)
    selected &= gaussian_filter(gain, 0.65) > 2 * config.threshold
    if config.min_contrast:
        selected &= strength >= config.min_contrast * _rms(lines)
    count = int(np.count_nonzero(selected))
    if (frame.mode == details.mode == "P" and frame.palette.tobytes() == details.palette.tobytes()
            and frame.info.get("transparency") == details.info.get("transparency")
            and np.array_equal(base[..., 3][selected], donor[..., 3][selected])):
        output = frame.copy()
        output.paste(details, mask=Image.fromarray(selected))
    else:
        pixels = base.copy()
        pixels[..., :3][selected] = donor[..., :3][selected]
        output = Image.fromarray(pixels)
    return output, count
