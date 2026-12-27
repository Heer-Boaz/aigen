"""XPixel's four-step Klein 4B model, with the local LoRA and prompt embeddings."""
from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from aigen.image_io import image_alpha, open_image
from aigen.model_artifacts import ModelArtifactComponent
from aigen.progress import StatusReporter
from aigen.runtime_profiles import MODELS_ROOT


XPIXEL_MODEL = "xpixel-flux2"
XPIXEL_ROOT = MODELS_ROOT / "flux2/rhinoc/xpixel-flux2"
XPIXEL_BACKBONE = MODELS_ROOT / "flux2/black-forest-labs/FLUX.2-klein-4B"
XPIXEL_LORA = XPIXEL_ROOT / "flux2_pixel_lora_v8_5_1.safetensors"
XPIXEL_EMBEDDINGS = XPIXEL_ROOT / "prompt_cache_128.pt"
XPIXEL_OUTLINES = {1: "Soft", 2: "Thin", 3: "Dark"}
Transparency = Literal["auto", "source", "rgba", "rgb"]


class XPixelSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    long_side: int = Field(default=64, ge=12, le=96)
    outline: int = Field(default=3, ge=1, le=3)
    transparency: Transparency = "auto"
    seed: int = Field(default=42, ge=0, lt=2**63)


XPIXEL_DEFAULTS = XPixelSettings()


class XPixelError(RuntimeError):
    pass


def xpixel_components() -> tuple[ModelArtifactComponent, ...]:
    package = find_spec("xpixel")
    if package is None:
        raise XPixelError("XPixel is optional. Run scripts/install_xpixel.sh to install it")
    source = Path(package.origin).parent
    return (
        ModelArtifactComponent("XPixel CUDA", source, tuple(source / name for name in (
            "pipeline_torch.py", "kv_cache.py", "lattice.py", "preprocess.py", "prompts.py",
        ))),
        ModelArtifactComponent("XPixel adapter and prompts", XPIXEL_ROOT, (XPIXEL_LORA, XPIXEL_EMBEDDINGS)),
        ModelArtifactComponent("Klein 4B", XPIXEL_BACKBONE, tuple(
            XPIXEL_BACKBONE / part / name for part in ("transformer", "vae")
            for name in ("config.json", "diffusion_pytorch_model.safetensors")
        )),
    )


class XPixelizer:
    """A session owns the weights. Sizes, outlines and seeds can change between calls."""

    def __init__(self) -> None:
        try:
            import torch
            from xpixel.pipeline_torch import XPixelTorchPipeline
        except ImportError as error:
            raise XPixelError(f"Run scripts/install_xpixel.sh to install XPixel. {error}") from error
        if not torch.cuda.is_available():
            raise XPixelError("XPixel requires a CUDA GPU")
        self.pipeline = XPixelTorchPipeline(
            device="cuda", backbone_path=XPIXEL_BACKBONE, lora_path=XPIXEL_LORA,
            prompt_cache_path=XPIXEL_EMBEDDINGS, local_files_only=True,
        )

    def __enter__(self) -> XPixelizer:
        return self

    def __exit__(self, *exc: object) -> None:
        import torch

        del self.pipeline
        torch.cuda.empty_cache()

    def pixelize_files(
        self, sources: tuple[Path, ...], outputs: tuple[Path, ...],
        settings: XPixelSettings, progress: StatusReporter,
    ) -> tuple[dict[str, object], ...]:
        reports = []
        for source, output in zip(sources, outputs, strict=True):
            reports.append(self.pixelize(source, output, settings))
            progress.step(f"Pixelized {source.name}")
        return tuple(reports)

    def pixelize(self, source: Path, destination: Path, settings: XPixelSettings) -> dict[str, object]:
        with open_image(source) as image:
            mode = settings.transparency
            alpha = image_alpha(image) if mode == "source" else None
            if mode == "source":
                mode = "rgba" if alpha is not None else "rgb"
            result = self.pipeline.pixelate(
                image, target_long=settings.long_side, outline_mode=settings.outline,
                transparent=mode, seed=settings.seed,
            )
            output = result.image
            if alpha is not None:
                # Keep the model's color plane, even where its generated mask lost foreground.
                mask = alpha.resize(output.size, Image.Resampling.BOX)
                output.putalpha(mask.convert("1", dither=Image.Dither.NONE))
        output.save(destination, format="PNG")
        return {
            "model": XPIXEL_MODEL, "long_side": settings.long_side, "outline": settings.outline,
            "seed": settings.seed, "transparency": settings.transparency,
            "mask": "source" if alpha is not None else "generated" if result.is_sbs else "opaque",
            "width": result.grid_w, "height": result.grid_h, "scale": result.scale,
        }
