from __future__ import annotations

import gc
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from aigen.generation.runtime_diagnostics import cuda_memory_stats
from aigen.progress import StatusReporter
from aigen.runtime_profiles import MODELS_ROOT
from aigen.model_artifacts import local_model_files


ANIMEGEN_MODEL_REVISION = "6278659f803518d72dd312a1f522e3b34b1afd72"
ANIMEGEN_BASE_MODEL_REVISION = "596658fd9ca6b7b71d5057529bbf319ecbc61d74"
ANIMEGEN_LIGHTNING_REVISION = "18bccf8884ec0a078eed79785eb4ef13ea16ce1e"
ANIMEGEN_DEFAULT_PRECISION = "fp8"
ANIMEGEN_PRECISIONS = ("fp8", "bf16")
ANIMEGEN_DEFAULT_FRAMES = 81
ANIMEGEN_DEFAULT_FPS = 16
ANIMEGEN_MAX_AREA = 832 * 480
ANIMEGEN_IMPLEMENTATION_REVISION = "3"


@dataclass(frozen=True)
class AnimeGenSamplingProfile:
    steps: int
    guidance: float
    flow_shift: float
    lightning: bool


@dataclass(frozen=True)
class ResolvedAnimeGenSettings:
    frames: int
    fps: int
    sampling: str
    steps: int
    precision: str
    profile: AnimeGenSamplingProfile
    keyframe_fit: str = "stretch"


ANIMEGEN_SAMPLING_PROFILES = {
    "lightning-4": AnimeGenSamplingProfile(
        steps=4,
        guidance=1.0,
        flow_shift=3.0,
        lightning=True,
    ),
    "lightning-8": AnimeGenSamplingProfile(
        steps=8,
        guidance=1.0,
        flow_shift=3.0,
        lightning=True,
    ),
    "lightning-16": AnimeGenSamplingProfile(
        steps=16,
        guidance=1.0,
        flow_shift=3.0,
        lightning=True,
    ),
    "full-40": AnimeGenSamplingProfile(
        steps=40,
        guidance=3.5,
        flow_shift=5.0,
        lightning=False,
    ),
}
ANIMEGEN_SAMPLINGS = tuple(ANIMEGEN_SAMPLING_PROFILES)
ANIMEGEN_DEFAULT_SAMPLING = "lightning-8"


class AnimeGenI2VError(RuntimeError):
    pass


@dataclass(frozen=True)
class AnimeGenInstallation:
    model: Path
    base: Path
    lightning: Path
    files: tuple[Path, ...]


def resolve_animegen_installation(*, lightning_required: bool) -> AnimeGenInstallation:
    model, base, lightning = _animegen_model_root(), _base_model_root(), _lightning_model_root()
    files = _validate_models(model, base, lightning, lightning_required=lightning_required)
    return AnimeGenInstallation(model, base, lightning, files)


def animegen_sampling_profile(sampling: str) -> AnimeGenSamplingProfile:
    try:
        return ANIMEGEN_SAMPLING_PROFILES[sampling]
    except KeyError as error:
        raise AnimeGenI2VError(
            f"unsupported AnimeGen-I2V sampling profile: {sampling}"
        ) from error


def resolve_animegen_settings(
    *,
    frames: int,
    fps: int,
    sampling: str,
    steps: int | None,
    precision: str,
    keyframe_fit: str = "stretch",
) -> ResolvedAnimeGenSettings:
    if frames < 5 or (frames - 1) % 4 != 0:
        raise AnimeGenI2VError(
            "AnimeGen-I2V frames must be 5 or more in increments of 4"
        )
    if fps <= 0:
        raise AnimeGenI2VError("frames per second must be positive")
    if keyframe_fit not in ("crop", "pad", "stretch"):
        raise AnimeGenI2VError(f"unsupported keyframe fit: {keyframe_fit}")
    profile = animegen_sampling_profile(sampling)
    resolved_steps = profile.steps if steps is None else steps
    if resolved_steps <= 0:
        raise AnimeGenI2VError("AnimeGen-I2V steps must be positive")
    if precision not in ANIMEGEN_PRECISIONS:
        raise AnimeGenI2VError(
            f"unsupported AnimeGen-I2V precision: {precision}"
        )
    return ResolvedAnimeGenSettings(
        frames=frames,
        fps=fps,
        sampling=sampling,
        steps=resolved_steps,
        precision=precision,
        profile=profile,
        keyframe_fit=keyframe_fit,
    )


@dataclass(frozen=True)
class AnimeGenClip:
    prompt: str
    image: Path
    last_image: Path | None
    output: Path
    frames: int
    fps: int
    seed: int
    keyframe_fit: str = "stretch"

    @property
    def config(self) -> Path:
        return self.output.with_name(f"{self.output.stem}_config.json")


@dataclass(frozen=True)
class AnimeGenI2VResult:
    output: Path
    config: Path
    image: Path
    last_image: Path | None
    width: int
    height: int
    frames: int
    fps: int
    sampling: str
    steps: int
    guidance: float
    flow_shift: float
    scheduler: str
    precision: str
    seed: int
    elapsed_seconds: float
    cuda_memory: dict[str, int]
    keyframe_fit: str = "stretch"

    def to_json(self) -> dict[str, Any]:
        return {
            "status": "completed",
            "kind": f"animegen-i2v-{self.sampling}",
            "output": self.output.as_posix(),
            "output_bytes": self.output.stat().st_size,
            "config": self.config.as_posix(),
            "image": self.image.as_posix(),
            "last_image": self.last_image.as_posix() if self.last_image is not None else None,
            "width": self.width,
            "height": self.height,
            "frames": self.frames,
            "fps": self.fps,
            "sampling": self.sampling,
            "steps": self.steps,
            "guidance": self.guidance,
            "flow_shift": self.flow_shift,
            "scheduler": self.scheduler,
            "precision": self.precision,
            "seed": self.seed,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "cuda_memory": self.cuda_memory,
            "keyframe_fit": self.keyframe_fit,
        }


def generate_animegen_i2v(
    clips: Sequence[AnimeGenClip],
    *,
    sampling: str,
    steps: int | None,
    precision: str,
    progress: StatusReporter,
    installation: AnimeGenInstallation | None = None,
    on_output: Callable[[AnimeGenI2VResult], None] | None = None,
) -> tuple[AnimeGenI2VResult, ...]:
    """Load the model once and make every clip with it, in the given order."""
    if not clips:
        raise AnimeGenI2VError("AnimeGen-I2V requires at least one clip")
    clips = tuple(_validate_clip(clip) for clip in clips)
    settings = tuple(resolve_animegen_settings(
        frames=clip.frames, fps=clip.fps, sampling=sampling, steps=steps,
        precision=precision, keyframe_fit=clip.keyframe_fit,
    ) for clip in clips)
    if len({clip.output for clip in clips}) != len(clips):
        raise AnimeGenI2VError("AnimeGen-I2V clips need an output of their own")
    profile, effective_steps = settings[0].profile, settings[0].steps
    if installation is None:
        installation = resolve_animegen_installation(lightning_required=profile.lightning)

    progress.phase(f"load AnimeGen-I2V {precision}")
    torch, pipeline, export_to_video = _load_pipeline(
        animegen_model=installation.model,
        base_model=installation.base,
        lightning_model=installation.lightning,
        sampling=profile,
        precision=precision,
        progress=progress,
    )
    try:
        results = []
        for clip in clips:
            result = _generate_clip(
                clip, torch=torch, pipeline=pipeline, export_to_video=export_to_video, sampling=sampling,
                profile=profile, steps=effective_steps, precision=precision, installation=installation,
                progress=progress,
            )
            results.append(result)
            if on_output is not None:
                on_output(result)
        progress.phase("AnimeGen-I2V generation completed")
        return tuple(results)
    finally:
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()
        # Streamed offloading pins the models in RAM, and empty_cache only returns video memory.
        torch.accelerator.empty_host_cache()


def _generate_clip(
    clip: AnimeGenClip,
    *,
    torch: Any,
    pipeline: Any,
    export_to_video: Any,
    sampling: str,
    profile: AnimeGenSamplingProfile,
    steps: int,
    precision: str,
    installation: AnimeGenInstallation,
    progress: StatusReporter,
) -> AnimeGenI2VResult:
    from aigen.image_io import fit_image_canvas, picture_on_white

    start = picture_on_white(clip.image)
    width, height = _canvas_size(
        start.width,
        start.height,
        max_area=ANIMEGEN_MAX_AREA,
        multiple_of=pipeline.vae_scale_factor_spatial * pipeline.transformer.config.patch_size[1],
    )
    start = fit_image_canvas(start, (width, height), clip.keyframe_fit)
    end = (
        fit_image_canvas(picture_on_white(clip.last_image), (width, height), clip.keyframe_fit)
        if clip.last_image is not None
        else None
    )
    clip.output.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    progress.begin(steps, f"AnimeGen-I2V {sampling} seed {clip.seed}")
    started = time.monotonic()
    prompt = clip.prompt.strip()
    frames = pipeline(
        image=start,
        last_image=end,
        prompt=prompt,
        height=height,
        width=width,
        num_frames=clip.frames,
        guidance_scale=profile.guidance,
        guidance_scale_2=profile.guidance,
        num_inference_steps=steps,
        generator=torch.Generator("cuda").manual_seed(clip.seed),
        callback_on_step_end=_denoise_progress_callback(progress, seed=clip.seed, steps=steps),
    ).frames[0]
    progress.phase(f"encode AnimeGen-I2V seed {clip.seed}")
    export_to_video(frames, clip.output.as_posix(), fps=clip.fps)
    elapsed_seconds = time.monotonic() - started
    memory = cuda_memory_stats(torch, "cuda")
    config = {
        "kind": f"animegen-i2v-{sampling}-config",
        "model": {
            "repo_id": "aidealab/AnimeGen-I2V",
            "revision": ANIMEGEN_MODEL_REVISION,
            "path": installation.model.as_posix(),
        },
        "base_model": {
            "repo_id": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "revision": ANIMEGEN_BASE_MODEL_REVISION,
            "path": installation.base.as_posix(),
        },
        "request": {
            "prompt": prompt,
            "image": clip.image.as_posix(),
            "last_image": clip.last_image.as_posix() if clip.last_image is not None else None,
            "keyframe_fit": clip.keyframe_fit,
            "width": width,
            "height": height,
            "frames": clip.frames,
            "fps": clip.fps,
            "sampling": sampling,
            "steps": steps,
            "guidance": profile.guidance,
            "flow_shift": profile.flow_shift,
            "precision": precision,
            "seed": clip.seed,
        },
        "runtime": {
            "scheduler": type(pipeline.scheduler).__name__,
            "storage_dtype": "float8_e4m3fn" if precision == "fp8" else "bfloat16",
            "compute_dtype": "bfloat16",
            "offload": (
                "leaf-level group offload with streamed on-demand pinning"
                if precision == "bf16"
                else "leaf-level group offload with CUDA stream prefetch"
            ),
            "cuda_memory": memory,
        },
        "elapsed_seconds": round(elapsed_seconds, 3),
    }
    if profile.lightning:
        config["lightning"] = {
            "repo_id": "lightx2v/Wan2.2-Lightning",
            "revision": ANIMEGEN_LIGHTNING_REVISION,
            "path": installation.lightning.as_posix(),
        }
    clip.config.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return AnimeGenI2VResult(
        output=clip.output,
        config=clip.config,
        image=clip.image,
        last_image=clip.last_image,
        width=width,
        height=height,
        frames=clip.frames,
        fps=clip.fps,
        sampling=sampling,
        steps=steps,
        guidance=profile.guidance,
        flow_shift=profile.flow_shift,
        scheduler=type(pipeline.scheduler).__name__,
        precision=precision,
        seed=clip.seed,
        elapsed_seconds=elapsed_seconds,
        cuda_memory=memory,
        keyframe_fit=clip.keyframe_fit,
    )


def _load_pipeline(
    *,
    animegen_model: Path,
    base_model: Path,
    lightning_model: Path,
    sampling: AnimeGenSamplingProfile,
    precision: str,
    progress: StatusReporter,
) -> tuple[Any, Any, Any]:
    try:
        import torch
        from diffusers import (
            AutoencoderKLWan,
            FlowMatchEulerDiscreteScheduler,
            UniPCMultistepScheduler,
            WanImageToVideoPipeline,
            WanTransformer3DModel,
        )
        from diffusers.utils import export_to_video
    except ImportError as error:
        raise AnimeGenI2VError(
            "AnimeGen-I2V requires the generation dependencies from scripts/setup_venv.sh"
        ) from error

    transformer_high = WanTransformer3DModel.from_pretrained(
        animegen_model,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    progress.step("loaded AnimeGen-I2V high-noise transformer")

    transformer_low = WanTransformer3DModel.from_pretrained(
        animegen_model,
        subfolder="transformer_2",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    progress.step("loaded AnimeGen-I2V low-noise transformer")

    vae = AutoencoderKLWan.from_pretrained(
        base_model,
        subfolder="vae",
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    scheduler = (
        FlowMatchEulerDiscreteScheduler(shift=sampling.flow_shift)
        if sampling.lightning
        else UniPCMultistepScheduler.from_pretrained(
            base_model,
            subfolder="scheduler",
            flow_shift=sampling.flow_shift,
            local_files_only=True,
        )
    )
    pipeline = WanImageToVideoPipeline.from_pretrained(
        base_model,
        transformer=transformer_high,
        transformer_2=transformer_low,
        scheduler=scheduler,
        vae=vae,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    if sampling.lightning:
        lightning = (
            lightning_model
            / "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1"
        )
        pipeline.load_lora_weights(
            lightning,
            weight_name="high_noise_model.safetensors",
            adapter_name="high",
            local_files_only=True,
        )
        pipeline.load_lora_weights(
            lightning,
            weight_name="low_noise_model.safetensors",
            adapter_name="low",
            load_into_transformer_2=True,
            local_files_only=True,
        )
        pipeline.set_adapters(
            ["high", "low"],
            adapter_weights=[1.0, 1.0],
        )
    if precision == "fp8":
        transformer_high.enable_layerwise_casting(
            storage_dtype=torch.float8_e4m3fn,
            compute_dtype=torch.bfloat16,
        )
        transformer_low.enable_layerwise_casting(
            storage_dtype=torch.float8_e4m3fn,
            compute_dtype=torch.bfloat16,
        )
    pipeline.set_progress_bar_config(disable=True)
    progress.phase("configure streamed AnimeGen-I2V group offload")
    pipeline.enable_group_offload(
        onload_device=torch.device("cuda"),
        offload_device=torch.device("cpu"),
        offload_type="leaf_level",
        non_blocking=True,
        use_stream=True,
        low_cpu_mem_usage=precision == "bf16",
    )
    progress.step("configured streamed AnimeGen-I2V group offload")
    return torch, pipeline, export_to_video


def _canvas_size(
    width: int,
    height: int,
    *,
    max_area: int,
    multiple_of: int,
) -> tuple[int, int]:
    aspect_ratio = height / width
    target_height = round(math.sqrt(max_area * aspect_ratio)) // multiple_of * multiple_of
    target_width = round(math.sqrt(max_area / aspect_ratio)) // multiple_of * multiple_of
    return target_width, target_height


def _denoise_progress_callback(
    progress: StatusReporter,
    *,
    seed: int,
    steps: int,
) -> Any:
    def callback(
        _pipeline: Any,
        step: int,
        _timestep: Any,
        callback_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        progress.step(f"AnimeGen-I2V seed {seed} step {step + 1}/{steps}")
        return callback_kwargs

    return callback


def _validate_clip(clip: AnimeGenClip) -> AnimeGenClip:
    if not clip.prompt.strip():
        raise AnimeGenI2VError("video motion prompt must not be empty")
    image = clip.image.expanduser().resolve()
    last_image = clip.last_image.expanduser().resolve() if clip.last_image is not None else None
    clip = replace(clip, image=image, last_image=last_image, output=clip.output.expanduser().resolve())
    if not image.is_file():
        raise AnimeGenI2VError(f"start image does not exist: {image}")
    if last_image is not None and not last_image.is_file():
        raise AnimeGenI2VError(f"end image does not exist: {last_image}")
    if clip.output.suffix.lower() != ".mp4":
        raise AnimeGenI2VError("AnimeGen-I2V output must use the .mp4 extension")
    for path in (clip.output, clip.config):
        if path.exists():
            raise AnimeGenI2VError(f"output already exists: {path}")
    return clip


def _animegen_model_root() -> Path:
    return MODELS_ROOT / "animegen/aidealab/AnimeGen-I2V"


def _base_model_root() -> Path:
    return MODELS_ROOT / "animegen/Wan-AI/Wan2.2-I2V-A14B-Diffusers"


def _lightning_model_root() -> Path:
    return MODELS_ROOT / "animegen/lightx2v/Wan2.2-Lightning"


def _validate_models(
    animegen_model: Path,
    base_model: Path,
    lightning_model: Path,
    *,
    lightning_required: bool,
) -> tuple[Path, ...]:
    required = [
        animegen_model / "transformer/config.json",
        animegen_model / "transformer/diffusion_pytorch_model.safetensors.index.json",
        animegen_model / "transformer_2/config.json",
        animegen_model / "transformer_2/diffusion_pytorch_model.safetensors.index.json",
        base_model / "model_index.json",
        base_model / "scheduler/scheduler_config.json",
        base_model / "text_encoder/model.safetensors.index.json",
        base_model / "text_encoder/config.json",
        base_model / "tokenizer/tokenizer.json",
        base_model / "tokenizer/tokenizer_config.json",
        base_model / "tokenizer/special_tokens_map.json",
        base_model / "tokenizer/spiece.model",
        base_model / "vae/config.json",
        base_model / "vae/diffusion_pytorch_model.safetensors",
    ]
    if lightning_required:
        required.extend(
            (
                lightning_model
                / "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors",
                lightning_model
                / "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors",
            )
        )
    try:
        return local_model_files(tuple(required))
    except (OSError, ValueError, KeyError) as error:
        raise AnimeGenI2VError(f"AnimeGen-I2V model set is incomplete: {error}") from error
