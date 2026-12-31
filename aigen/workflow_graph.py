from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType
from typing import Annotated, Literal, TypeAlias, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aigen.generation.xpixel import XPixelSettings


_STABLE_ID_PATTERN = r"^[A-Za-z][A-Za-z0-9_-]*$"
StableId: TypeAlias = Annotated[
    str,
    Field(min_length=1, max_length=128, pattern=_STABLE_ID_PATTERN),
]


class ArtifactType(StrEnum):
    MASK = "mask"
    IMAGE = "image"
    IMAGE_BATCH = "image-batch"
    REFERENCE_PACK = "reference-pack"
    LORA = "lora"
    VIDEO = "video"
    IMAGE_SEQUENCE = "image-sequence"
    IMAGE_COLLECTION = "image-collection"
    AUDIO = "audio"
    KEYFRAME = "keyframe"


class NodeKind(StrEnum):
    BIND_MASK = "bind-mask"
    SAM_SEGMENT = "sam-segment"
    CHARACTER_REFINE = "character-refine"
    IMAGE_SOURCE = "image-source"
    REFERENCE_PACK = "reference-pack"
    LORA_SOURCE = "lora-source"
    IMAGE_EDIT = "image-edit"
    CHARACTER_EDIT = "character-edit"
    IMAGE_COLLECTION = "image-collection"
    IMAGE_SELECTION = "image-selection"
    RESIZE = "resize"
    COLOR_TRANSFER = "color-transfer"
    OPTIMAL_SEAM = "optimal-seam"
    COMPOSE_CANVAS = "compose-canvas"
    ALPHA_THRESHOLD = "alpha-threshold"
    REMOVE_BACKGROUND = "remove-background"
    PALETTE_REDUCTION = "palette-reduction"
    IMAGE_POSTPROCESS = "image-postprocess"
    IMAGE_EXPORT = "image-export"
    ANIMEGEN_I2V = "animegen-i2v"
    VIDEO_CONTACT_SHEET = "video-contact-sheet"
    EXTRACT_VIDEO_FRAMES = "extract-video-frames"
    IMAGES_TO_FRAMES = "images-to-frames"
    INSPECT_SPRITE_SHEET = "inspect-sprite-sheet"
    SPLIT_SPRITE_SHEET = "split-sprite-sheet"
    FIT_FRAMES = "fit-frames"
    PACK_SPRITE_SHEET = "pack-sprite-sheet"
    INSPECT_FRAMES = "inspect-frames"
    COMPARE_FRAMES = "compare-frames"
    CHECK_FOOTING = "check-footing"
    COMPARE_ANIMATIONS = "compare-animations"
    COMPARISON_GRID = "comparison-grid"
    SPRITE_LINEUP = "sprite-lineup"
    ANIMATION_GRID = "animation-grid"
    SCALE_FRAMES = "scale-frames"
    TURN_FRAMES = "turn-frames"
    CUT_OUT_FRAMES = "cut-out-frames"
    NUDGE_FRAMES = "nudge-frames"
    MATCH_FRAME_COLORS = "match-frame-colors"
    REFINE_FRAMES = "refine-frames"
    TRANSFER_DETAILS = "transfer-details"
    SELECT_VARIANTS = "select-variants"
    MAKE_PALETTE = "make-palette"
    APPLY_PALETTE = "apply-palette"
    OVERLAY_PART = "overlay-part"
    TRIM_FRAMES = "trim-frames"
    PICK_FRAMES = "pick-frames"
    TIME_FRAMES = "time-frames"
    EXPORT_FRAMES = "export-frames"
    EXPORT_GIF = "export-gif"
    FRAME_POSTPROCESS = "frame-postprocess"
    VIDEO_SOURCE = "video-source"
    AUDIO_SOURCE = "audio-source"
    POSITIONED_KEYFRAME = "positioned-keyframe"
    LTX23 = "ltx23-keyframes"
    HUNYUAN_I2V = "hunyuanvideo15-i2v"
    ASSEMBLE_VIDEO = "assemble-video"


class WorkflowModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NodeLayout(WorkflowModel):
    x: int = Field(default=0, ge=0)
    y: int = Field(default=0, ge=0)


class ResizeConfig(WorkflowModel):
    mode: Literal["fit", "pad", "crop", "stretch"] = "fit"
    width: int = Field(default=1024, ge=0)
    height: int = Field(default=1024, ge=0)

    @model_validator(mode="after")
    def validate_size(self) -> ResizeConfig:
        if not self.width and not self.height:
            raise ValueError("Resize needs a positive width or height")
        return self


class ColorTransferConfig(WorkflowModel):
    sigma: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    strength: float = Field(default=1.0, ge=0, le=1)


class OptimalSeamConfig(WorkflowModel):
    offset_x: int = 0
    offset_y: int = 0
    window: str = ""
    keep: Literal["top", "bottom", "left", "right", "horizontal-contour", "vertical-contour"] = "top"
    start: str = ""
    end: str = ""
    contour: str = ""
    result: Literal["join", "cutout"] = "join"
    tolerance: float = Field(default=0, ge=0, allow_inf_nan=False)
    step_cost: float = Field(default=16, gt=0, allow_inf_nan=False)
    neighbor_weight: float = Field(default=0.25, ge=0, allow_inf_nan=False)


class ComposeCanvasConfig(WorkflowModel):
    width: int = Field(default=256, gt=0)
    height: int = Field(default=256, gt=0)
    background: str = "transparent"
    positions: dict[str, tuple[int, int]] = Field(default_factory=dict)
    check_left: str = ""
    check_right: str = ""
    region: str = ""
    alpha_min: int = Field(default=1, ge=1, le=255)


class AlphaThresholdConfig(WorkflowModel):
    threshold: int = Field(default=128, ge=0, le=255)


class RemoveBackgroundConfig(WorkflowModel):
    tolerance: int = Field(default=0, ge=0, le=255)
    enclosed: bool = False


class PaletteReductionConfig(WorkflowModel):
    colors: int = Field(default=32, ge=2, le=256)


class ImageSourceConfig(WorkflowModel):
    path: str = ""
    mode: Literal["file", "directory"] = "file"
    filter: str = "*"


class ImageExportConfig(WorkflowModel):
    path: str = ""
    filename: str = "{original_name}"
    format: Literal["original", "png", "webp", "jpeg"] = "original"
    replace: bool = False


class VideoSourceConfig(WorkflowModel):
    path: str = ""


class AudioSourceConfig(WorkflowModel):
    path: str = ""
    stream_index: int | None = Field(default=None, ge=0)


class PositionedKeyframeConfig(WorkflowModel):
    frame: int = Field(default=0, ge=0)


class ReferencePackConfig(WorkflowModel):
    path: str = ""


class LoraSourceConfig(WorkflowModel):
    path: str = ""
    weight: float = 1.0


class ImageEditConfig(WorkflowModel):
    backend: str
    prompt: str = ""
    seed_mode: Literal["fixed", "random"] = "fixed"
    seed: int = 0
    aspect_ratio: str = ""
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    steps: int | None = Field(default=None, gt=0)
    guidance: float | None = None
    strength: float | None = None
    sampler: str | None = None
    scheduler: str | None = None


class CharacterEditConfig(ImageEditConfig):
    backend: Literal["flux2-klein", "qwen-image-edit-2511-lightning"] = "flux2-klein"
    candidates: int = Field(default=2, ge=1)
    max_iterations: int = Field(default=2, ge=1)
    upscale_long_side: int | None = Field(default=2048, gt=0)
    pose_mode: Literal["native", "keypoint"] = "native"
    structure_control: Literal["depth", "edge"] = "depth"
    max_sequence_length: int | None = Field(default=None, ge=1, le=1024)
    guidance_scale: float | None = None


class BindMaskConfig(WorkflowModel):
    source_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    mask_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class SamSegmentConfig(WorkflowModel):
    engine: Literal["sam2", "sam1", "anime"] = "sam2"
    device: Literal["cuda", "cpu"] = "cuda"
    prompt_mode: Literal["auto", "box", "points", "box+points"] = "auto"
    mask_candidate: int | None = Field(default=None, ge=0, le=2)
    box: str = ""
    positive_points: str = ""
    negative_points: str = ""
    threshold: float = 28.0
    grow: int = 0
    feather: int = Field(default=0, ge=0)
    fill_holes: bool = True
    largest_component: bool = True
    invert: bool = False


class CharacterRefineConfig(WorkflowModel):
    backend: Literal["qwen-image-edit-2511-lightning"] = "qwen-image-edit-2511-lightning"
    prompt: str = ""
    seed_mode: Literal["fixed", "random"] = "fixed"
    seed: int = 0
    steps: int = Field(default=8, ge=1)
    guidance: Literal[1.0] = 1.0
    guidance_scale: Literal[1.0] = 1.0
    strength: float = Field(default=1.0, gt=0, le=1)
    max_side: int | None = Field(default=None, ge=16)
    max_sequence_length: int = Field(default=512, ge=1, le=1024)
    sampler: Literal["flowmatch-euler", "euler-ancestral"] = "flowmatch-euler"
    scheduler: Literal["flowmatch-dynamic-shift", "simple"] = "flowmatch-dynamic-shift"
    candidates: int = Field(default=2, ge=1)
    max_iterations: int = Field(default=2, ge=1)


class ImageResultReference(WorkflowModel):
    manifest_path: str = Field(min_length=1)
    producer_signature: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_port: str = Field(min_length=1)
    filename: str | None = None
    artifact_identity: str = Field(min_length=1)


class ImageCollectionConfig(WorkflowModel):
    pass


class ImageSelectionConfig(WorkflowModel):
    selected: ImageResultReference | None = None


class VosrPostprocessConfig(WorkflowModel):
    model: Literal["vosr-1.4b-ms-upscale"] = "vosr-1.4b-ms-upscale"
    sizing: Literal["long-side", "scale"]
    long_side: int | None = Field(gt=0)
    scale: int = Field(gt=0)
    infer_steps: int = Field(gt=0)
    cfg_scale: float
    weak_cond_strength_aelq: float
    align_method: Literal["wavelet", "adain", "nofix"]
    tile_size: int = Field(gt=0)
    seed_mode: Literal["fixed", "random"] = "fixed"
    seed: int


class IllustrationUpscaleConfig(WorkflowModel):
    model: Literal[
        "illustrationjanai-dat2",
        "illustrationjanai-esrgan",
        "animesharp-x4",
    ] = "illustrationjanai-dat2"
    long_side: int | None = Field(gt=0)


class WuPixelizationConfig(WorkflowModel):
    model: Literal["wu-pixelization"] = "wu-pixelization"
    cell_size: int = Field(gt=0)


class XPixelConfig(XPixelSettings):
    model: Literal["xpixel-flux2"] = "xpixel-flux2"
    seed_mode: Literal["fixed", "random"] = "fixed"


class PixelArtFixerConfig(WorkflowModel):
    model: Literal["pixel-art-fixer"] = "pixel-art-fixer"
    mode: Literal["full", "fast"]
    low_memory: bool
    force_step: float | None = Field(gt=0)


ImagePostprocessConfig: TypeAlias = Annotated[
    VosrPostprocessConfig
    | IllustrationUpscaleConfig
    | WuPixelizationConfig
    | XPixelConfig
    | PixelArtFixerConfig,
    Field(discriminator="model"),
]


class AnimeGenI2VConfig(WorkflowModel):
    prompt: str = ""
    seed_mode: Literal["fixed", "random"] = "fixed"
    seed: int = 0
    frames: int = Field(gt=0)
    fps: int = Field(gt=0)
    sampling: str
    steps: int | None = Field(default=None, gt=0)
    precision: str
    keyframe_fit: Literal["crop", "pad", "stretch"] = "stretch"


class Ltx23Config(WorkflowModel):
    prompt: str = ""
    negative_prompt: str = ""
    seed_mode: Literal["fixed", "random"] = "fixed"
    seed: int = 0
    resolution: str = "640x640"
    frames: int = Field(default=121, gt=0)
    fps: int = Field(default=24, gt=0)
    steps: int = Field(default=15, gt=0)
    phases: int = 1
    solver: str = "res2s"
    conditioning_strength: float = 1.0
    model: str = "nvfp4"
    keyframe_fit: Literal["crop", "pad", "stretch"] = "crop"


class HunyuanI2VConfig(WorkflowModel):
    prompt: str = ""
    seed_mode: Literal["fixed", "random"] = "fixed"
    seed: int = 0
    frames: int = Field(default=49, gt=0)
    steps: int = 8
    overlap_group_offloading: bool = True


class AssembleVideoConfig(WorkflowModel):
    audio_policy: Literal["preserve", "remove", "replace"] = "preserve"
    background: str = "black"


class VideoContactSheetConfig(WorkflowModel):
    pass


class ExtractVideoFramesConfig(WorkflowModel):
    pass


class ImagesToFramesConfig(WorkflowModel):
    fps: int = Field(default=12, gt=0)


class PackSpriteSheetConfig(WorkflowModel):
    columns: int = Field(default=4, gt=0)
    margin: int = Field(default=0, ge=0)
    spacing: int = Field(default=0, ge=0)


class InspectSpriteSheetConfig(WorkflowModel):
    threshold: int = Field(default=128, ge=1, le=255)
    min_area: int = Field(default=1, ge=1)
    margin: int = Field(default=0, ge=0)


class SplitSpriteSheetConfig(PackSpriteSheetConfig):
    rows: int = Field(default=3, gt=0)
    cell_width: int = Field(default=0, ge=0)
    cell_height: int = Field(default=0, ge=0)
    count: int = Field(default=0, ge=0)
    fps: int = Field(default=12, gt=0)
    mode: Literal["grid", "components", "auto", "areas"] = "grid"
    room: float = Field(default=0, ge=0, allow_inf_nan=False)
    areas: str = ""
    threshold: int = Field(default=128, ge=1, le=255)
    min_area: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_count(self) -> SplitSpriteSheetConfig:
        if self.mode in ("grid", "components") and self.count > self.columns * self.rows:
            raise ValueError("Frame count exceeds the number of cells")
        return self


class FitFramesConfig(WorkflowModel):
    width: int = Field(default=160, ge=0)
    height: int = Field(default=128, ge=0)
    anchor: Literal["canvas", "canvas-bottom", "center", "centroid", "bottom", "base", "top"] = "canvas"
    floor: Literal["none", "each", "all"] = "none"
    resample: Literal["none", "nearest", "box", "lanczos"] = "nearest"
    padding: int = Field(default=0, ge=0)
    base_rows: int = Field(default=4, gt=0)
    threshold: int = Field(default=1, ge=1, le=255)
    hard_alpha: int = Field(default=0, ge=0, le=255)

    @model_validator(mode="after")
    def validate_bounds(self) -> FitFramesConfig:
        if any(0 < axis <= 2 * self.padding for axis in (self.width, self.height)):
            raise ValueError("Padding leaves no space for the frames")
        return self


# The point that a game draws a frame by.
Pivot: TypeAlias = Literal["bottom", "center"]


class InspectFramesConfig(WorkflowModel):
    columns: int = Field(default=4, gt=0)
    tile_size: int = Field(default=192, gt=0)
    threshold: int = Field(default=128, ge=1, le=255)
    base_rows: int = Field(default=4, gt=0)
    min_area: int = Field(default=1, gt=0)


class CompareFramesConfig(WorkflowModel):
    pairing: Literal["previous", "loop", "first"] = "loop"
    view: Literal["difference", "overlay", "side-by-side"] = "difference"
    columns: int = Field(default=2, gt=0)
    tile_size: int = Field(default=160, gt=0)
    tolerance: int = Field(default=0, ge=0, le=254)


class CheckFootingConfig(WorkflowModel):
    speed: float = Field(default=2, allow_inf_nan=False)
    fps: int = Field(default=60, gt=0)
    base_rows: int = Field(default=4, gt=0)


class CompareAnimationsConfig(WorkflowModel):
    names: str = ""
    width: int = Field(default=1600, gt=0)
    scale: int = Field(default=1, ge=1, le=8)
    colors: int = Field(default=8, ge=1, le=32)
    pivot: Pivot = "bottom"


class ComparisonGridConfig(WorkflowModel):
    row_labels: str = ""
    column_labels: str = ""
    scale: int = Field(default=1, ge=1, le=8)
    pivot: Pivot = "bottom"

    @property
    def labels(self) -> tuple[list[str], list[str]]:
        return ([s.strip() for s in self.row_labels.splitlines() if s.strip()],
                [s.strip() for s in self.column_labels.splitlines() if s.strip()])


class SpriteLineupConfig(WorkflowModel):
    width: int = Field(default=320, gt=0)
    height: int = Field(default=240, gt=0)
    display_width: int = Field(default=0, ge=0)
    display_height: int = Field(default=0, ge=0)
    reference_height: int = Field(default=0, ge=0)
    heights: str = ""
    unit: str = ""
    names: str = ""
    caption: str = ""
    guides: bool = False
    baseline: int = Field(default=0, ge=0)
    inset: int = Field(default=0, ge=0)
    crop_height: int = Field(default=0, ge=0)


class AnimationGridConfig(WorkflowModel):
    columns: int = Field(default=2, gt=0)
    spacing: int = Field(default=4, ge=0)
    background: str = "#0d1523"


class ScaleFramesConfig(WorkflowModel):
    factor: float = Field(default=0.25, gt=0, allow_inf_nan=False)
    factors: str = ""
    pixel_aspect: str = "1:1"
    resample: Literal["box", "area", "nearest", "bilinear", "hamming", "bicubic", "lanczos"] = "box"
    gamma: float = Field(default=1, gt=0, allow_inf_nan=False)
    contrast: Literal["none", "rgb", "joint"] = "none"
    edge_ink: float = Field(default=0, ge=0, allow_inf_nan=False)
    grid: Literal["fixed", "shared", "sequence", "loop"] = "fixed"
    focus: str = ""
    sharpen: int = Field(default=60, ge=0)
    threshold: int = Field(default=128, ge=1, le=255)
    mirror: bool = False
    keep_pivot: bool = False
    pivot: Pivot = "bottom"


class CutOutFramesConfig(WorkflowModel):
    grow: int = Field(default=0, ge=-128, le=128)
    min_area: int = Field(default=1, ge=1)
    solid: str = ""
    shadow: str = ""


class TurnFramesConfig(WorkflowModel):
    turns: str = ""


class NudgeFramesConfig(WorkflowModel):
    offsets: str = ""
    pivot: Pivot = "bottom"


class MatchFrameColorsConfig(WorkflowModel):
    strength: float = Field(default=0.5, ge=0, le=1)
    measure: int = Field(default=1, ge=0)
    frames: str = ""


class RefineFramesConfig(WorkflowModel):
    radius: int = Field(default=1, ge=0)
    sigma: float = Field(default=28, gt=0, allow_inf_nan=False)
    mix: float = Field(default=0, ge=0, le=1)
    ink: float = Field(default=0, ge=0, le=1)


class TransferDetailsConfig(WorkflowModel):
    threshold: float = Field(default=14, ge=0, le=255)
    min_contrast: float = Field(default=0, ge=0, allow_inf_nan=False)


class SelectVariantsConfig(WorkflowModel):
    names: str = ""
    mode: Literal["shared", "sequence", "loop"] = "loop"
    focus: str = ""
    ignore_outline: bool = False
    detail: float = Field(default=0.25, ge=0, allow_inf_nan=False)
    grain: float = Field(default=1, ge=0, allow_inf_nan=False)
    stability: float = Field(default=1, ge=0, allow_inf_nan=False)
    switch_cost: float = Field(default=0.25, ge=0, allow_inf_nan=False)
    pins: str = ""


class MakePaletteConfig(WorkflowModel):
    colors: int = Field(default=255, ge=1, le=255)
    bits: int = Field(default=8, ge=1, le=8)


class ApplyPaletteConfig(WorkflowModel):
    despeckle: int = Field(default=0, ge=0, le=255)


class OverlayPartConfig(WorkflowModel):
    placements: str = ""
    factor: float = Field(default=0.25, gt=0, allow_inf_nan=False)
    sharpen: int = Field(default=60, ge=0)
    pivot: Pivot = "bottom"


class TrimFramesConfig(WorkflowModel):
    pivot: Pivot = "bottom"
    together: bool = False


class PickFramesConfig(WorkflowModel):
    frames: str = "1"


class TimeFramesConfig(WorkflowModel):
    fps: int = Field(default=60, gt=0)
    holds: str = "4"
    repeat: int = Field(default=1, gt=0)


class ExportFramesConfig(WorkflowModel):
    path: str = ""
    filename: str = "{number}"
    first: int = Field(default=1, ge=0)
    replace: bool = False
    max_width: int = Field(default=0, ge=0)
    max_height: int = Field(default=0, ge=0)


class ExportGifConfig(WorkflowModel):
    path: str = ""
    filename: str = "animation.gif"
    scale: int = Field(default=1, ge=1)
    background: str = "transparent"
    plays: int = Field(default=0, ge=0, le=65536)
    replace: bool = False


AnimationConfig: TypeAlias = (
    ImagesToFramesConfig | InspectSpriteSheetConfig | SplitSpriteSheetConfig | FitFramesConfig
    | PackSpriteSheetConfig | InspectFramesConfig | CompareFramesConfig | CheckFootingConfig | CompareAnimationsConfig
    | ComparisonGridConfig | SpriteLineupConfig | AnimationGridConfig
    | CutOutFramesConfig | ScaleFramesConfig | TurnFramesConfig | NudgeFramesConfig | MatchFrameColorsConfig
    | RefineFramesConfig | TransferDetailsConfig | SelectVariantsConfig | MakePaletteConfig
    | ApplyPaletteConfig | OverlayPartConfig | TrimFramesConfig | PickFramesConfig | TimeFramesConfig | ExportFramesConfig
    | ExportGifConfig
)


FramePostprocessConfig: TypeAlias = ImagePostprocessConfig


class WorkflowNodeBase(WorkflowModel):
    id: StableId
    title: str = Field(min_length=1, max_length=160)
    layout: NodeLayout = Field(default_factory=NodeLayout)


class ResizeNode(WorkflowNodeBase):
    kind: Literal[NodeKind.RESIZE] = NodeKind.RESIZE
    config: ResizeConfig = Field(default_factory=ResizeConfig)


class ColorTransferNode(WorkflowNodeBase):
    kind: Literal[NodeKind.COLOR_TRANSFER] = NodeKind.COLOR_TRANSFER
    config: ColorTransferConfig = Field(default_factory=ColorTransferConfig)


class OptimalSeamNode(WorkflowNodeBase):
    kind: Literal[NodeKind.OPTIMAL_SEAM] = NodeKind.OPTIMAL_SEAM
    config: OptimalSeamConfig = Field(default_factory=OptimalSeamConfig)


class ComposeCanvasNode(WorkflowNodeBase):
    kind: Literal[NodeKind.COMPOSE_CANVAS] = NodeKind.COMPOSE_CANVAS
    config: ComposeCanvasConfig = Field(default_factory=ComposeCanvasConfig)


class AlphaThresholdNode(WorkflowNodeBase):
    kind: Literal[NodeKind.ALPHA_THRESHOLD] = NodeKind.ALPHA_THRESHOLD
    config: AlphaThresholdConfig = Field(default_factory=AlphaThresholdConfig)


class RemoveBackgroundNode(WorkflowNodeBase):
    kind: Literal[NodeKind.REMOVE_BACKGROUND] = NodeKind.REMOVE_BACKGROUND
    config: RemoveBackgroundConfig = Field(default_factory=RemoveBackgroundConfig)


class PaletteReductionNode(WorkflowNodeBase):
    kind: Literal[NodeKind.PALETTE_REDUCTION] = NodeKind.PALETTE_REDUCTION
    config: PaletteReductionConfig = Field(default_factory=PaletteReductionConfig)


class ImageExportNode(WorkflowNodeBase):
    kind: Literal[NodeKind.IMAGE_EXPORT] = NodeKind.IMAGE_EXPORT
    config: ImageExportConfig = Field(default_factory=ImageExportConfig)


class ImageSourceNode(WorkflowNodeBase):
    kind: Literal[NodeKind.IMAGE_SOURCE] = NodeKind.IMAGE_SOURCE
    config: ImageSourceConfig = Field(default_factory=ImageSourceConfig)


class VideoSourceNode(WorkflowNodeBase):
    kind: Literal[NodeKind.VIDEO_SOURCE] = NodeKind.VIDEO_SOURCE
    config: VideoSourceConfig = Field(default_factory=VideoSourceConfig)


class AudioSourceNode(WorkflowNodeBase):
    kind: Literal[NodeKind.AUDIO_SOURCE] = NodeKind.AUDIO_SOURCE
    config: AudioSourceConfig = Field(default_factory=AudioSourceConfig)


class PositionedKeyframeNode(WorkflowNodeBase):
    kind: Literal[NodeKind.POSITIONED_KEYFRAME] = NodeKind.POSITIONED_KEYFRAME
    config: PositionedKeyframeConfig = Field(default_factory=PositionedKeyframeConfig)


class ReferencePackNode(WorkflowNodeBase):
    kind: Literal[NodeKind.REFERENCE_PACK] = NodeKind.REFERENCE_PACK
    config: ReferencePackConfig = Field(default_factory=ReferencePackConfig)


class LoraSourceNode(WorkflowNodeBase):
    kind: Literal[NodeKind.LORA_SOURCE] = NodeKind.LORA_SOURCE
    config: LoraSourceConfig = Field(default_factory=LoraSourceConfig)


class ImageEditNode(WorkflowNodeBase):
    kind: Literal[NodeKind.IMAGE_EDIT] = NodeKind.IMAGE_EDIT
    config: ImageEditConfig


class CharacterEditNode(WorkflowNodeBase):
    kind: Literal[NodeKind.CHARACTER_EDIT] = NodeKind.CHARACTER_EDIT
    config: CharacterEditConfig = Field(default_factory=CharacterEditConfig)


class BindMaskNode(WorkflowNodeBase):
    kind: Literal[NodeKind.BIND_MASK] = NodeKind.BIND_MASK
    config: BindMaskConfig = Field(default_factory=BindMaskConfig)


class SamSegmentNode(WorkflowNodeBase):
    kind: Literal[NodeKind.SAM_SEGMENT] = NodeKind.SAM_SEGMENT
    config: SamSegmentConfig = Field(default_factory=SamSegmentConfig)


class CharacterRefineNode(WorkflowNodeBase):
    kind: Literal[NodeKind.CHARACTER_REFINE] = NodeKind.CHARACTER_REFINE
    config: CharacterRefineConfig = Field(default_factory=CharacterRefineConfig)


class ImageCollectionNode(WorkflowNodeBase):
    kind: Literal[NodeKind.IMAGE_COLLECTION] = NodeKind.IMAGE_COLLECTION
    config: ImageCollectionConfig = Field(default_factory=ImageCollectionConfig)


class ImageSelectionNode(WorkflowNodeBase):
    kind: Literal[NodeKind.IMAGE_SELECTION] = NodeKind.IMAGE_SELECTION
    config: ImageSelectionConfig = Field(default_factory=ImageSelectionConfig)


class ImagePostprocessNode(WorkflowNodeBase):
    kind: Literal[NodeKind.IMAGE_POSTPROCESS] = NodeKind.IMAGE_POSTPROCESS
    config: ImagePostprocessConfig


class AnimeGenI2VNode(WorkflowNodeBase):
    kind: Literal[NodeKind.ANIMEGEN_I2V] = NodeKind.ANIMEGEN_I2V
    config: AnimeGenI2VConfig


class Ltx23Node(WorkflowNodeBase):
    kind: Literal[NodeKind.LTX23] = NodeKind.LTX23
    config: Ltx23Config = Field(default_factory=Ltx23Config)


class HunyuanI2VNode(WorkflowNodeBase):
    kind: Literal[NodeKind.HUNYUAN_I2V] = NodeKind.HUNYUAN_I2V
    config: HunyuanI2VConfig = Field(default_factory=HunyuanI2VConfig)


class AssembleVideoNode(WorkflowNodeBase):
    kind: Literal[NodeKind.ASSEMBLE_VIDEO] = NodeKind.ASSEMBLE_VIDEO
    config: AssembleVideoConfig = Field(default_factory=AssembleVideoConfig)


class VideoContactSheetNode(WorkflowNodeBase):
    kind: Literal[NodeKind.VIDEO_CONTACT_SHEET] = NodeKind.VIDEO_CONTACT_SHEET
    config: VideoContactSheetConfig = Field(default_factory=VideoContactSheetConfig)


class ExtractVideoFramesNode(WorkflowNodeBase):
    kind: Literal[NodeKind.EXTRACT_VIDEO_FRAMES] = NodeKind.EXTRACT_VIDEO_FRAMES
    config: ExtractVideoFramesConfig = Field(default_factory=ExtractVideoFramesConfig)


class ImagesToFramesNode(WorkflowNodeBase):
    kind: Literal[NodeKind.IMAGES_TO_FRAMES] = NodeKind.IMAGES_TO_FRAMES
    config: ImagesToFramesConfig = Field(default_factory=ImagesToFramesConfig)


class InspectSpriteSheetNode(WorkflowNodeBase):
    kind: Literal[NodeKind.INSPECT_SPRITE_SHEET] = NodeKind.INSPECT_SPRITE_SHEET
    config: InspectSpriteSheetConfig = Field(default_factory=InspectSpriteSheetConfig)


class SplitSpriteSheetNode(WorkflowNodeBase):
    kind: Literal[NodeKind.SPLIT_SPRITE_SHEET] = NodeKind.SPLIT_SPRITE_SHEET
    config: SplitSpriteSheetConfig = Field(default_factory=SplitSpriteSheetConfig)


class FitFramesNode(WorkflowNodeBase):
    kind: Literal[NodeKind.FIT_FRAMES] = NodeKind.FIT_FRAMES
    config: FitFramesConfig = Field(default_factory=FitFramesConfig)


class PackSpriteSheetNode(WorkflowNodeBase):
    kind: Literal[NodeKind.PACK_SPRITE_SHEET] = NodeKind.PACK_SPRITE_SHEET
    config: PackSpriteSheetConfig = Field(default_factory=PackSpriteSheetConfig)


class InspectFramesNode(WorkflowNodeBase):
    kind: Literal[NodeKind.INSPECT_FRAMES] = NodeKind.INSPECT_FRAMES
    config: InspectFramesConfig = Field(default_factory=InspectFramesConfig)


class CompareFramesNode(WorkflowNodeBase):
    kind: Literal[NodeKind.COMPARE_FRAMES] = NodeKind.COMPARE_FRAMES
    config: CompareFramesConfig = Field(default_factory=CompareFramesConfig)


class ScaleFramesNode(WorkflowNodeBase):
    kind: Literal[NodeKind.SCALE_FRAMES] = NodeKind.SCALE_FRAMES
    config: ScaleFramesConfig = Field(default_factory=ScaleFramesConfig)


class CheckFootingNode(WorkflowNodeBase):
    kind: Literal[NodeKind.CHECK_FOOTING] = NodeKind.CHECK_FOOTING
    config: CheckFootingConfig = Field(default_factory=CheckFootingConfig)


class CompareAnimationsNode(WorkflowNodeBase):
    kind: Literal[NodeKind.COMPARE_ANIMATIONS] = NodeKind.COMPARE_ANIMATIONS
    config: CompareAnimationsConfig = Field(default_factory=CompareAnimationsConfig)


class ComparisonGridNode(WorkflowNodeBase):
    kind: Literal[NodeKind.COMPARISON_GRID] = NodeKind.COMPARISON_GRID
    config: ComparisonGridConfig = Field(default_factory=ComparisonGridConfig)


class SpriteLineupNode(WorkflowNodeBase):
    kind: Literal[NodeKind.SPRITE_LINEUP] = NodeKind.SPRITE_LINEUP
    config: SpriteLineupConfig = Field(default_factory=SpriteLineupConfig)


class AnimationGridNode(WorkflowNodeBase):
    kind: Literal[NodeKind.ANIMATION_GRID] = NodeKind.ANIMATION_GRID
    config: AnimationGridConfig = Field(default_factory=AnimationGridConfig)


class CutOutFramesNode(WorkflowNodeBase):
    kind: Literal[NodeKind.CUT_OUT_FRAMES] = NodeKind.CUT_OUT_FRAMES
    config: CutOutFramesConfig = Field(default_factory=CutOutFramesConfig)


class TurnFramesNode(WorkflowNodeBase):
    kind: Literal[NodeKind.TURN_FRAMES] = NodeKind.TURN_FRAMES
    config: TurnFramesConfig = Field(default_factory=TurnFramesConfig)


class NudgeFramesNode(WorkflowNodeBase):
    kind: Literal[NodeKind.NUDGE_FRAMES] = NodeKind.NUDGE_FRAMES
    config: NudgeFramesConfig = Field(default_factory=NudgeFramesConfig)


class MatchFrameColorsNode(WorkflowNodeBase):
    kind: Literal[NodeKind.MATCH_FRAME_COLORS] = NodeKind.MATCH_FRAME_COLORS
    config: MatchFrameColorsConfig = Field(default_factory=MatchFrameColorsConfig)


class RefineFramesNode(WorkflowNodeBase):
    kind: Literal[NodeKind.REFINE_FRAMES] = NodeKind.REFINE_FRAMES
    config: RefineFramesConfig = Field(default_factory=RefineFramesConfig)


class TransferDetailsNode(WorkflowNodeBase):
    kind: Literal[NodeKind.TRANSFER_DETAILS] = NodeKind.TRANSFER_DETAILS
    config: TransferDetailsConfig = Field(default_factory=TransferDetailsConfig)


class SelectVariantsNode(WorkflowNodeBase):
    kind: Literal[NodeKind.SELECT_VARIANTS] = NodeKind.SELECT_VARIANTS
    config: SelectVariantsConfig = Field(default_factory=SelectVariantsConfig)


class MakePaletteNode(WorkflowNodeBase):
    kind: Literal[NodeKind.MAKE_PALETTE] = NodeKind.MAKE_PALETTE
    config: MakePaletteConfig = Field(default_factory=MakePaletteConfig)


class ApplyPaletteNode(WorkflowNodeBase):
    kind: Literal[NodeKind.APPLY_PALETTE] = NodeKind.APPLY_PALETTE
    config: ApplyPaletteConfig = Field(default_factory=ApplyPaletteConfig)


class OverlayPartNode(WorkflowNodeBase):
    kind: Literal[NodeKind.OVERLAY_PART] = NodeKind.OVERLAY_PART
    config: OverlayPartConfig = Field(default_factory=OverlayPartConfig)


class TrimFramesNode(WorkflowNodeBase):
    kind: Literal[NodeKind.TRIM_FRAMES] = NodeKind.TRIM_FRAMES
    config: TrimFramesConfig = Field(default_factory=TrimFramesConfig)


class PickFramesNode(WorkflowNodeBase):
    kind: Literal[NodeKind.PICK_FRAMES] = NodeKind.PICK_FRAMES
    config: PickFramesConfig = Field(default_factory=PickFramesConfig)


class TimeFramesNode(WorkflowNodeBase):
    kind: Literal[NodeKind.TIME_FRAMES] = NodeKind.TIME_FRAMES
    config: TimeFramesConfig = Field(default_factory=TimeFramesConfig)


class ExportFramesNode(WorkflowNodeBase):
    kind: Literal[NodeKind.EXPORT_FRAMES] = NodeKind.EXPORT_FRAMES
    config: ExportFramesConfig = Field(default_factory=ExportFramesConfig)


class ExportGifNode(WorkflowNodeBase):
    kind: Literal[NodeKind.EXPORT_GIF] = NodeKind.EXPORT_GIF
    config: ExportGifConfig = Field(default_factory=ExportGifConfig)


AnimationNode: TypeAlias = (
    ImagesToFramesNode | InspectSpriteSheetNode | SplitSpriteSheetNode | FitFramesNode
    | PackSpriteSheetNode | InspectFramesNode | CompareFramesNode | CheckFootingNode | CompareAnimationsNode
    | ComparisonGridNode | SpriteLineupNode | AnimationGridNode
    | CutOutFramesNode | ScaleFramesNode | TurnFramesNode | NudgeFramesNode | MatchFrameColorsNode
    | RefineFramesNode | TransferDetailsNode | SelectVariantsNode | MakePaletteNode
    | ApplyPaletteNode | OverlayPartNode | TrimFramesNode | PickFramesNode | TimeFramesNode
    | ExportFramesNode | ExportGifNode
)


class FramePostprocessNode(WorkflowNodeBase):
    kind: Literal[NodeKind.FRAME_POSTPROCESS] = NodeKind.FRAME_POSTPROCESS
    config: FramePostprocessConfig


# Pixel transforms reuse cached frame files with the current input timing and audio.
FramePixelTransform: TypeAlias = (
    FramePostprocessNode | CutOutFramesNode | FitFramesNode | ScaleFramesNode | TurnFramesNode | NudgeFramesNode
    | MatchFrameColorsNode | RefineFramesNode | TransferDetailsNode | SelectVariantsNode
    | OverlayPartNode | TrimFramesNode | ApplyPaletteNode
)


WorkflowNode: TypeAlias = Annotated[
    ImageSourceNode
    | ReferencePackNode
    | LoraSourceNode
    | ImageEditNode
    | CharacterEditNode
    | BindMaskNode
    | SamSegmentNode
    | CharacterRefineNode
    | ImageCollectionNode
    | ImageSelectionNode
    | ResizeNode
    | ColorTransferNode
    | OptimalSeamNode
    | ComposeCanvasNode
    | AlphaThresholdNode
    | RemoveBackgroundNode
    | PaletteReductionNode
    | ImageExportNode
    | ImagePostprocessNode
    | AnimeGenI2VNode
    | VideoContactSheetNode
    | ExtractVideoFramesNode
    | AnimationNode
    | FramePostprocessNode
    | VideoSourceNode
    | AudioSourceNode
    | PositionedKeyframeNode
    | Ltx23Node
    | HunyuanI2VNode
    | AssembleVideoNode,
    Field(discriminator="kind"),
]


class NodePortRef(WorkflowModel):
    node_id: StableId
    port: str = Field(min_length=1, max_length=64, pattern=_STABLE_ID_PATTERN)

    @property
    def layer_key(self) -> str:
        """One stable name per source on a multiple input, independent of title and stacking order."""
        return self.node_id if self.port == "image" else f"{self.node_id}.{self.port}"


class WorkflowConnection(WorkflowModel):
    id: StableId
    source: NodePortRef
    target: NodePortRef
    order: int = Field(default=0, ge=0)


@dataclass(frozen=True)
class PortDefinition:
    name: str
    artifact_types: tuple[ArtifactType, ...]
    required: bool = False
    multiple: bool = False
    label: str = ""


@dataclass(frozen=True)
class NodeDefinition:
    kind: NodeKind
    label: str
    inputs: tuple[PortDefinition, ...] = ()
    outputs: tuple[PortDefinition, ...] = ()

    def input(self, name: str) -> PortDefinition | None:
        return next((port for port in self.inputs if port.name == name), None)

    def output(self, name: str) -> PortDefinition | None:
        return next((port for port in self.outputs if port.name == name), None)


def port_definitions_compatible(
    source: PortDefinition,
    target: PortDefinition,
) -> bool:
    return any(
        artifact_type in target.artifact_types
        for artifact_type in source.artifact_types
    )


_IMAGE_OUTPUT = PortDefinition("image", (ArtifactType.IMAGE,), label="Image")
# An image, or a sequence of one frame.
_ONE_PICTURE = (ArtifactType.IMAGE, ArtifactType.IMAGE_SEQUENCE)
_FRAMES_INPUT = PortDefinition("images", (ArtifactType.IMAGE_SEQUENCE,), required=True, label="Frames")
_ANIMATIONS_INPUT = PortDefinition("images", (ArtifactType.IMAGE_SEQUENCE,), required=True, multiple=True, label="Animations")
_VIDEO_OUTPUT = PortDefinition("video", (ArtifactType.VIDEO,), label="Video")
_SEQUENCE_OUTPUT = PortDefinition(
    "images",
    (ArtifactType.IMAGE_SEQUENCE,),
    label="Images",
)

NODE_DEFINITIONS = MappingProxyType(
    {
        NodeKind.CHARACTER_EDIT: NodeDefinition(
            kind=NodeKind.CHARACTER_EDIT, label="Character edit",
            inputs=(
                PortDefinition("references", (ArtifactType.IMAGE, ArtifactType.REFERENCE_PACK), required=True, multiple=True, label="References"),
                PortDefinition("loras", (ArtifactType.LORA,), multiple=True, label="LoRAs"),
                PortDefinition("pose", (ArtifactType.IMAGE,), label="Pose source"),
                PortDefinition("scene", (ArtifactType.IMAGE,), label="Scene source"),
            ),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.VIDEO_SOURCE: NodeDefinition(kind=NodeKind.VIDEO_SOURCE, label="Video file", outputs=(_VIDEO_OUTPUT,)),
        NodeKind.AUDIO_SOURCE: NodeDefinition(kind=NodeKind.AUDIO_SOURCE, label="Audio track",
            outputs=(PortDefinition("audio", (ArtifactType.AUDIO,), label="Audio"),)),
        NodeKind.POSITIONED_KEYFRAME: NodeDefinition(kind=NodeKind.POSITIONED_KEYFRAME, label="Positioned keyframe",
            inputs=(PortDefinition("image", (ArtifactType.IMAGE,), required=True, label="Image"),),
            outputs=(PortDefinition("keyframe", (ArtifactType.KEYFRAME,), label="Keyframe"),)),
        NodeKind.LTX23: NodeDefinition(kind=NodeKind.LTX23, label="LTX-2.3",
            inputs=(PortDefinition("keyframes", (ArtifactType.KEYFRAME,), required=True, multiple=True, label="Keyframes"),),
            outputs=(_VIDEO_OUTPUT,)),
        NodeKind.HUNYUAN_I2V: NodeDefinition(kind=NodeKind.HUNYUAN_I2V, label="HunyuanVideo-1.5",
            inputs=(PortDefinition("start", (ArtifactType.IMAGE,), required=True, label="Start"),), outputs=(_VIDEO_OUTPUT,)),
        NodeKind.ASSEMBLE_VIDEO: NodeDefinition(kind=NodeKind.ASSEMBLE_VIDEO, label="Assemble video",
            inputs=(_FRAMES_INPUT,
                    PortDefinition("audio", (ArtifactType.AUDIO,), label="Replacement audio")), outputs=(_VIDEO_OUTPUT,)),
        NodeKind.IMAGE_SOURCE: NodeDefinition(
            kind=NodeKind.IMAGE_SOURCE,
            label="Image",
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.BIND_MASK: NodeDefinition(kind=NodeKind.BIND_MASK, label="Bind mask to source",
            inputs=(PortDefinition("source", (ArtifactType.IMAGE,), required=True, label="Source"),
                    PortDefinition("image", (ArtifactType.IMAGE,), required=True, label="Mask image")),
            outputs=(PortDefinition("mask", (ArtifactType.MASK,), label="Mask"),)),
        NodeKind.SAM_SEGMENT: NodeDefinition(kind=NodeKind.SAM_SEGMENT, label="SAM segmentation",
            inputs=(PortDefinition("source", (ArtifactType.IMAGE,), required=True, label="Source"),),
            outputs=(PortDefinition("mask", (ArtifactType.MASK,), label="Mask"),
                     PortDefinition("cutout", (ArtifactType.IMAGE,), label="Cutout"),
                     PortDefinition("preview", (ArtifactType.IMAGE,), label="Preview"))),
        NodeKind.CHARACTER_REFINE: NodeDefinition(kind=NodeKind.CHARACTER_REFINE, label="Qwen regional edit",
            inputs=(PortDefinition("source", (ArtifactType.IMAGE,), required=True, label="Source"),
                    PortDefinition("mask", (ArtifactType.MASK,), required=True, label="Mask"),
                    PortDefinition("references", (ArtifactType.IMAGE, ArtifactType.REFERENCE_PACK), multiple=True, label="References"),
                    PortDefinition("loras", (ArtifactType.LORA,), multiple=True, label="LoRAs")),
            outputs=(_IMAGE_OUTPUT,)),
        NodeKind.REFERENCE_PACK: NodeDefinition(
            kind=NodeKind.REFERENCE_PACK,
            label="Reference pack",
            outputs=(
                PortDefinition(
                    "pack",
                    (ArtifactType.REFERENCE_PACK,),
                    label="Pack",
                ),
            ),
        ),
        NodeKind.LORA_SOURCE: NodeDefinition(
            kind=NodeKind.LORA_SOURCE,
            label="LoRA",
            outputs=(
                PortDefinition(
                    "lora",
                    (ArtifactType.LORA,),
                    label="LoRA",
                ),
            ),
        ),
        NodeKind.IMAGE_EDIT: NodeDefinition(
            kind=NodeKind.IMAGE_EDIT,
            label="Image edit",
            inputs=(
                PortDefinition(
                    "references",
                    (ArtifactType.IMAGE, ArtifactType.REFERENCE_PACK),
                    required=True,
                    multiple=True,
                    label="References",
                ),
                PortDefinition(
                    "loras",
                    (ArtifactType.LORA,),
                    multiple=True,
                    label="LoRAs",
                ),
            ),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.IMAGE_COLLECTION: NodeDefinition(
            kind=NodeKind.IMAGE_COLLECTION,
            label="Image variants",
            inputs=(PortDefinition("images", (ArtifactType.IMAGE,), required=True, multiple=True, label="Candidates"),),
            outputs=(PortDefinition("collection", (ArtifactType.IMAGE_COLLECTION,), label="Variants"),),
        ),
        NodeKind.IMAGE_SELECTION: NodeDefinition(
            kind=NodeKind.IMAGE_SELECTION,
            label="Selected image",
            inputs=(PortDefinition("collection", (ArtifactType.IMAGE_COLLECTION,), label="Choose from"),),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.IMAGE_EXPORT: NodeDefinition(
            kind=NodeKind.IMAGE_EXPORT, label="Image Export",
            inputs=(PortDefinition("image", (ArtifactType.IMAGE,), required=True, label="Image"),),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.RESIZE: NodeDefinition(
            kind=NodeKind.RESIZE, label="Resize",
            inputs=(PortDefinition("image", (ArtifactType.IMAGE,), required=True, label="Image"),),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.COLOR_TRANSFER: NodeDefinition(
            kind=NodeKind.COLOR_TRANSFER, label="Color Transfer",
            inputs=(
                PortDefinition("source", (ArtifactType.IMAGE,), required=True, label="Source"),
                PortDefinition("target", (ArtifactType.IMAGE,), required=True, label="Target"),
            ),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.OPTIMAL_SEAM: NodeDefinition(
            kind=NodeKind.OPTIMAL_SEAM, label="Optimal seam",
            inputs=(PortDefinition("a", _ONE_PICTURE, required=True, label="A · base"),
                    PortDefinition("b", _ONE_PICTURE, required=True, label="B · offset")),
            outputs=(_IMAGE_OUTPUT, PortDefinition("preview", (ArtifactType.IMAGE,), label="Seam preview")),
        ),
        NodeKind.COMPOSE_CANVAS: NodeDefinition(
            kind=NodeKind.COMPOSE_CANVAS, label="Compose canvas",
            inputs=(PortDefinition("layers", _ONE_PICTURE, required=True, multiple=True, label="Layers"),),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.ALPHA_THRESHOLD: NodeDefinition(
            kind=NodeKind.ALPHA_THRESHOLD, label="Alpha Threshold",
            inputs=(PortDefinition("image", (ArtifactType.IMAGE,), required=True, label="Image"),),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.REMOVE_BACKGROUND: NodeDefinition(
            kind=NodeKind.REMOVE_BACKGROUND, label="Remove flat background",
            inputs=(PortDefinition("image", (ArtifactType.IMAGE,), required=True, label="Image"),),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.PALETTE_REDUCTION: NodeDefinition(
            kind=NodeKind.PALETTE_REDUCTION, label="Palette Reduction",
            inputs=(PortDefinition("image", (ArtifactType.IMAGE,), required=True, label="Image"),),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.IMAGE_POSTPROCESS: NodeDefinition(
            kind=NodeKind.IMAGE_POSTPROCESS,
            label="Image postprocess",
            inputs=(
                PortDefinition(
                    "image",
                    (ArtifactType.IMAGE,),
                    required=True,
                    label="Image",
                ),
            ),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.ANIMEGEN_I2V: NodeDefinition(
            kind=NodeKind.ANIMEGEN_I2V,
            label="AnimeGen-I2V",
            inputs=(
                PortDefinition(
                    "start",
                    (ArtifactType.IMAGE,),
                    required=True,
                    label="Start",
                ),
                PortDefinition(
                    "end",
                    (ArtifactType.IMAGE,),
                    label="End",
                ),
            ),
            outputs=(_VIDEO_OUTPUT,),
        ),
        NodeKind.VIDEO_CONTACT_SHEET: NodeDefinition(
            kind=NodeKind.VIDEO_CONTACT_SHEET,
            label="Video contact sheet",
            inputs=(
                PortDefinition(
                    "video",
                    (ArtifactType.VIDEO,),
                    required=True,
                    label="Video",
                ),
            ),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.EXTRACT_VIDEO_FRAMES: NodeDefinition(
            kind=NodeKind.EXTRACT_VIDEO_FRAMES,
            label="Extract video frames",
            inputs=(
                PortDefinition(
                    "video",
                    (ArtifactType.VIDEO,),
                    required=True,
                    label="Video",
                ),
            ),
            outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.IMAGES_TO_FRAMES: NodeDefinition(
            kind=NodeKind.IMAGES_TO_FRAMES, label="Images to frames",
            inputs=(PortDefinition("images", (ArtifactType.IMAGE,), required=True, multiple=True, label="Images"),),
            outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.INSPECT_SPRITE_SHEET: NodeDefinition(
            kind=NodeKind.INSPECT_SPRITE_SHEET, label="Inspect sprite sheet",
            inputs=(PortDefinition("image", (ArtifactType.IMAGE,), required=True, label="Sheet"),),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.SPLIT_SPRITE_SHEET: NodeDefinition(
            kind=NodeKind.SPLIT_SPRITE_SHEET, label="Split sprite sheet",
            inputs=(PortDefinition("image", (ArtifactType.IMAGE,), required=True, label="Sheet"),),
            outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.FIT_FRAMES: NodeDefinition(
            kind=NodeKind.FIT_FRAMES, label="Fit frames",
            inputs=(_FRAMES_INPUT,), outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.PACK_SPRITE_SHEET: NodeDefinition(
            kind=NodeKind.PACK_SPRITE_SHEET, label="Pack sprite sheet",
            inputs=(_FRAMES_INPUT,), outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.INSPECT_FRAMES: NodeDefinition(
            kind=NodeKind.INSPECT_FRAMES, label="Inspect frames",
            inputs=(_FRAMES_INPUT,), outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.COMPARE_FRAMES: NodeDefinition(
            kind=NodeKind.COMPARE_FRAMES, label="Compare frames",
            inputs=(_FRAMES_INPUT, PortDefinition("reference", (ArtifactType.IMAGE_SEQUENCE, ArtifactType.IMAGE),
                                                 label="Reference")),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.CHECK_FOOTING: NodeDefinition(
            kind=NodeKind.CHECK_FOOTING, label="Check footing",
            inputs=(_FRAMES_INPUT,), outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.COMPARE_ANIMATIONS: NodeDefinition(
            kind=NodeKind.COMPARE_ANIMATIONS, label="Compare animations",
            inputs=(_ANIMATIONS_INPUT,),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.COMPARISON_GRID: NodeDefinition(
            kind=NodeKind.COMPARISON_GRID, label="Comparison grid",
            inputs=(PortDefinition("images", (ArtifactType.IMAGE_SEQUENCE, ArtifactType.IMAGE),
                                   required=True, multiple=True, label="Cells"),),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.SPRITE_LINEUP: NodeDefinition(
            kind=NodeKind.SPRITE_LINEUP, label="Sprite lineup",
            inputs=(PortDefinition("images", (ArtifactType.IMAGE_SEQUENCE, ArtifactType.IMAGE),
                                   required=True, multiple=True, label="Sprites"),),
            outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.ANIMATION_GRID: NodeDefinition(
            kind=NodeKind.ANIMATION_GRID, label="Animation grid",
            inputs=(PortDefinition("images", (ArtifactType.IMAGE_SEQUENCE, ArtifactType.IMAGE),
                                   required=True, multiple=True, label="Cells"),),
            outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.CUT_OUT_FRAMES: NodeDefinition(
            kind=NodeKind.CUT_OUT_FRAMES, label="Cut out frames",
            inputs=(_FRAMES_INPUT,), outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.TURN_FRAMES: NodeDefinition(
            kind=NodeKind.TURN_FRAMES, label="Turn frames",
            inputs=(_FRAMES_INPUT,), outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.SCALE_FRAMES: NodeDefinition(
            kind=NodeKind.SCALE_FRAMES, label="Scale frames",
            inputs=(_FRAMES_INPUT, PortDefinition("palette", (ArtifactType.IMAGE,), label="Palette")),
            outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.NUDGE_FRAMES: NodeDefinition(
            kind=NodeKind.NUDGE_FRAMES, label="Nudge frames",
            inputs=(_FRAMES_INPUT,), outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.MATCH_FRAME_COLORS: NodeDefinition(
            kind=NodeKind.MATCH_FRAME_COLORS, label="Match frame colors",
            inputs=(_FRAMES_INPUT, PortDefinition("reference", _ONE_PICTURE, required=True, label="Reference"),
                    PortDefinition("measured", _ONE_PICTURE, label="Measured picture")),
            outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.REFINE_FRAMES: NodeDefinition(
            kind=NodeKind.REFINE_FRAMES, label="Refine frames",
            inputs=(_FRAMES_INPUT, PortDefinition("guide", (ArtifactType.IMAGE_SEQUENCE,), multiple=True, label="Guides")),
            outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.TRANSFER_DETAILS: NodeDefinition(
            kind=NodeKind.TRANSFER_DETAILS, label="Transfer details",
            inputs=(_FRAMES_INPUT,
                    PortDefinition("details", (ArtifactType.IMAGE_SEQUENCE,), required=True, label="Details"),
                    PortDefinition("reference", (ArtifactType.IMAGE_SEQUENCE,), required=True, label="Reference")),
            outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.SELECT_VARIANTS: NodeDefinition(
            kind=NodeKind.SELECT_VARIANTS, label="Select variants",
            inputs=(PortDefinition("images", (ArtifactType.IMAGE_SEQUENCE,), required=True, label="Reference"),
                    PortDefinition("variants", (ArtifactType.IMAGE_SEQUENCE,), required=True, multiple=True, label="Variants")),
            outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.MAKE_PALETTE: NodeDefinition(
            kind=NodeKind.MAKE_PALETTE, label="Make palette",
            inputs=(PortDefinition("images", (ArtifactType.IMAGE_SEQUENCE, ArtifactType.IMAGE),
                                   required=True, multiple=True, label="Images"),),
            outputs=(_IMAGE_OUTPUT,),
        ),
        NodeKind.APPLY_PALETTE: NodeDefinition(
            kind=NodeKind.APPLY_PALETTE, label="Apply palette",
            inputs=(_FRAMES_INPUT, PortDefinition("palette", (ArtifactType.IMAGE,), required=True, label="Palette")),
            outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.OVERLAY_PART: NodeDefinition(
            kind=NodeKind.OVERLAY_PART, label="Overlay part",
            inputs=(_FRAMES_INPUT, PortDefinition("part", _ONE_PICTURE, required=True, label="Part")),
            outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.TRIM_FRAMES: NodeDefinition(
            kind=NodeKind.TRIM_FRAMES, label="Trim frames",
            inputs=(_FRAMES_INPUT,), outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.PICK_FRAMES: NodeDefinition(
            kind=NodeKind.PICK_FRAMES, label="Pick frames",
            inputs=(_FRAMES_INPUT,), outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.TIME_FRAMES: NodeDefinition(
            kind=NodeKind.TIME_FRAMES, label="Time frames",
            inputs=(_FRAMES_INPUT,), outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.EXPORT_FRAMES: NodeDefinition(
            kind=NodeKind.EXPORT_FRAMES, label="Export frames",
            inputs=(_FRAMES_INPUT,), outputs=(_SEQUENCE_OUTPUT,),
        ),
        NodeKind.EXPORT_GIF: NodeDefinition(
            kind=NodeKind.EXPORT_GIF, label="Export GIF",
            inputs=(_ANIMATIONS_INPUT,), outputs=(_VIDEO_OUTPUT,),
        ),
        NodeKind.FRAME_POSTPROCESS: NodeDefinition(
            kind=NodeKind.FRAME_POSTPROCESS,
            label="Frame postprocess",
            inputs=(
                PortDefinition(
                    "images",
                    (ArtifactType.IMAGE_SEQUENCE,),
                    required=True,
                    label="Images",
                ),
            ),
            outputs=(_SEQUENCE_OUTPUT,),
        ),
    }
)


def node_definition(kind: NodeKind) -> NodeDefinition:
    return NODE_DEFINITIONS[kind]


class WorkflowGraph(WorkflowModel):
    workflow_id: StableId = Field(default_factory=lambda: f"workflow-{uuid4().hex}")
    name: str = Field(min_length=1, max_length=160)
    nodes: tuple[WorkflowNode, ...] = ()
    connections: tuple[WorkflowConnection, ...] = ()

    def execution_inputs(self) -> dict[str, dict[str, tuple[WorkflowConnection, ...]]]:
        """A saved image choice is an artifact boundary, not a fresh generation."""
        incoming = self.incoming_connections()
        for node in self.nodes:
            if isinstance(node, ImageSelectionNode):
                incoming[node.id] = {}
            elif isinstance(node, AssembleVideoNode) and node.config.audio_policy != "replace":
                incoming[node.id].pop("audio", None)
        return incoming

    def execution_targets(self, targets: Sequence[str] | None = None) -> tuple[str, ...]:
        nodes = {node.id for node in self.nodes}
        if targets is None:
            connected = {wire.source.node_id for wire in self.connections}
            targets = tuple(node.id for node in self.nodes if node.id not in connected)
        unknown = set(targets) - nodes
        if unknown:
            raise ValueError(f"unknown workflow targets: {', '.join(sorted(unknown))}")
        return tuple(targets)

    def execution_scope(self, targets: Sequence[str] | None = None) -> tuple[str, ...]:
        incoming = self.execution_inputs()
        scope: set[str] = set()
        work = list(self.execution_targets(targets))
        while work:
            node_id = work.pop()
            if node_id in scope:
                continue
            scope.add(node_id)
            work.extend(wire.source.node_id for wires in incoming[node_id].values() for wire in wires)
        return tuple(node.id for node in self.nodes if node.id in scope)

    @model_validator(mode="after")
    def validate_graph(self) -> WorkflowGraph:
        nodes_by_id = _unique_by_id(self.nodes, "node")
        _unique_by_id(self.connections, "connection")
        connected_inputs: dict[tuple[str, str], int] = {}
        input_orders: dict[tuple[str, str], set[int]] = {}
        seen_routes: set[tuple[str, str, str, str]] = set()
        predecessors = {node.id: set() for node in self.nodes}

        for connection in self.connections:
            source_node = nodes_by_id.get(connection.source.node_id)
            target_node = nodes_by_id.get(connection.target.node_id)
            if source_node is None:
                raise ValueError(
                    f"connection {connection.id!r} references unknown source node "
                    f"{connection.source.node_id!r}"
                )
            if target_node is None:
                raise ValueError(
                    f"connection {connection.id!r} references unknown target node "
                    f"{connection.target.node_id!r}"
                )
            source_port = node_definition(source_node.kind).output(
                connection.source.port
            )
            if source_port is None:
                raise ValueError(
                    f"connection {connection.id!r} references unknown output "
                    f"{connection.source.node_id}.{connection.source.port}"
                )
            target_port = node_definition(target_node.kind).input(
                connection.target.port
            )
            if target_port is None:
                raise ValueError(
                    f"connection {connection.id!r} references unknown input "
                    f"{connection.target.node_id}.{connection.target.port}"
                )
            if not port_definitions_compatible(source_port, target_port):
                source_types = ", ".join(source_port.artifact_types)
                target_types = ", ".join(target_port.artifact_types)
                raise ValueError(
                    f"connection {connection.id!r} is incompatible: "
                    f"{connection.source.node_id}.{connection.source.port} "
                    f"produces {source_types}; "
                    f"{connection.target.node_id}.{connection.target.port} "
                    f"accepts {target_types}"
                )

            route = (
                connection.source.node_id,
                connection.source.port,
                connection.target.node_id,
                connection.target.port,
            )
            if route in seen_routes:
                raise ValueError(
                    f"duplicate connection route to "
                    f"{connection.target.node_id}.{connection.target.port}"
                )
            seen_routes.add(route)
            input_key = (connection.target.node_id, connection.target.port)
            input_count = connected_inputs.get(input_key, 0) + 1
            if input_count > 1 and not target_port.multiple:
                raise ValueError(
                    f"input {connection.target.node_id}.{connection.target.port} "
                    "accepts one connection"
                )
            if not target_port.multiple and connection.order != 0:
                raise ValueError(
                    f"single input {connection.target.node_id}."
                    f"{connection.target.port} requires connection order 0"
                )
            port_orders = input_orders.setdefault(input_key, set())
            if connection.order in port_orders:
                raise ValueError(
                    f"input {connection.target.node_id}.{connection.target.port} "
                    f"has duplicate connection order {connection.order}"
                )
            port_orders.add(connection.order)
            connected_inputs[input_key] = input_count
            predecessors[target_node.id].add(source_node.id)

        try:
            tuple(TopologicalSorter(predecessors).static_order())
        except CycleError as error:
            cycle = " -> ".join(error.args[1]) if len(error.args) > 1 else "unknown"
            raise ValueError(f"workflow graph contains a cycle: {cycle}") from error
        return self

    def node(self, node_id: str) -> WorkflowNode:
        return next(node for node in self.nodes if node.id == node_id)

    def incoming_connections(self) -> dict[str, dict[str, tuple[WorkflowConnection, ...]]]:
        incoming: dict[str, dict[str, list[WorkflowConnection]]] = {
            node.id: {} for node in self.nodes
        }
        for connection in self.connections:
            incoming[connection.target.node_id].setdefault(connection.target.port, []).append(connection)
        return {
            node_id: {
                port: tuple(sorted(connections, key=lambda connection: connection.order))
                for port, connections in ports.items()
            }
            for node_id, ports in incoming.items()
        }


ItemT = TypeVar("ItemT", WorkflowNodeBase, WorkflowConnection)


def _unique_by_id(
    items: Sequence[ItemT],
    label: str,
) -> dict[str, ItemT]:
    indexed: dict[str, ItemT] = {}
    for item in items:
        if item.id in indexed:
            raise ValueError(f"duplicate {label} id: {item.id!r}")
        indexed[item.id] = item
    return indexed
