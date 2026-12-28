"""Run still-image compositions in the normal image and directory executor."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from PIL import Image

from aigen.canvas_composition import CanvasPlan, compose_canvas
from aigen.image_io import open_image
from aigen.optimal_seam import SeamPlan, optimal_seam
from aigen.workflow_artifacts import ImageArtifact, ImageSequenceArtifact, picture_path
from aigen.workflow_cache import GeneratedNodeOutput
from aigen.workflow_graph import ArtifactType


def _layers(items: Sequence[ImageArtifact | ImageSequenceArtifact], plan: CanvasPlan) -> Iterator[Image.Image]:
    for (name, _, _), item in zip(plan.layers, items, strict=True):
        with open_image(Path(picture_path(item, name))) as source:
            yield source


def execute_composition(
    plan: CanvasPlan | SeamPlan, inputs: Mapping[str, Sequence[ImageArtifact | ImageSequenceArtifact]], staging: Path,
) -> dict[str, GeneratedNodeOutput]:
    outputs = {}
    if isinstance(plan, SeamPlan):
        with (open_image(Path(picture_path(inputs["a"][0], "A"))) as a,
              open_image(Path(picture_path(inputs["b"][0], "B"))) as b):
            image, preview, report = optimal_seam(a, b, plan)
        preview.save(staging / "preview.png")
        outputs["preview"] = GeneratedNodeOutput(ArtifactType.IMAGE, (staging / "preview.png",))
    else:
        image, report = compose_canvas(_layers(inputs["layers"], plan), plan)
    path = staging / "image.png"
    image.save(path)
    return {"image": GeneratedNodeOutput(ArtifactType.IMAGE, (path,), report=report), **outputs}
