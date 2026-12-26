"""Settings and results of a workflow by name, for the command line and for scripts."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from PIL import Image, ImageDraw
from pydantic import ValidationError

from aigen.artifact_actions import export_artifact
from aigen.frame_export import export_frame_sequence
from aigen.image_io import image_alpha, open_image
from aigen.manifest_io import atomic_write_json
from aigen.workflow_artifacts import (
    ImageArtifact, ImageBatchArtifact, ImageSequenceArtifact, MaskArtifact, VideoArtifact,
)
from aigen.workflow_edit_buffer import WorkflowPropertyEdit, document_with_property_edit
from aigen.workflow_graph import NodePortRef, WorkflowGraph, WorkflowNode, node_definition
from aigen.workflow_results import load_node_result


OVERVIEW_SIZE = 1600, 1200


def with_settings(node: WorkflowNode, values: Mapping[str, object]) -> WorkflowNode:
    """Change settings by name, as the editor does: a new model or backend brings its own defaults."""
    graph = WorkflowGraph(name=node.id, nodes=(node,))
    for field, value in values.items():
        if field not in type(node.config).model_fields:
            raise ValueError(f"{node.kind} has no {field}. It has: "
                             f"{', '.join(type(node.config).model_fields) or 'no settings'}")
        try:
            graph = document_with_property_edit(graph, WorkflowPropertyEdit(node.id, field, value))
        except ValidationError as error:
            reasons = "; ".join(detail["msg"] for detail in error.errors())
            raise ValueError(f"{node.id}.{field}={value!r}: {reasons}") from error
    return graph.node(node.id)


def set_values(graph: WorkflowGraph, assignments: Sequence[str]) -> WorkflowGraph:
    """Apply `node.field=value` to a copy of the document."""
    nodes = {node.id: node for node in graph.nodes}
    for assignment in assignments:
        name, separator, value = assignment.partition("=")
        node_id, dot, field = name.partition(".")
        if not separator or not dot:
            raise ValueError(f"Write a setting as node.field=value: {assignment!r}")
        nodes[_known(graph, node_id)] = with_settings(nodes[node_id], {field: value})
    return graph.model_copy(update={"nodes": tuple(nodes.values())})


def parse_saves(graph: WorkflowGraph, assignments: Sequence[str]) -> list[tuple[NodePortRef, Path]]:
    """Read `node=path` or `node.output=path`."""
    saves = []
    for assignment in assignments:
        name, separator, path = assignment.partition("=")
        if not separator or not path:
            raise ValueError(f"Write a result to save as node=path: {assignment!r}")
        node_id, _, port = name.partition(".")
        outputs = [output.name for output in node_definition(graph.node(_known(graph, node_id)).kind).outputs]
        if port not in outputs and (port or len(outputs) > 1):
            raise ValueError(f"{node_id} has these outputs: {', '.join(outputs)}")
        saves.append((NodePortRef(node_id=node_id, port=port or outputs[0]), Path(path)))
    return saves


def _known(graph: WorkflowGraph, node_id: str) -> str:
    names = [node.id for node in graph.nodes]
    if node_id not in names:
        raise ValueError(f"There is no node {node_id!r}. There are: {', '.join(names)}")
    return node_id


def save_results(manifests: Mapping[str, Path], saves: Sequence[tuple[NodePortRef, Path]]) -> None:
    """Write results under chosen names, over an earlier file with that name.

    Several images go to a directory, or together in one overview when the path is a file name.
    A .json path takes what was measured, such as the report of Inspect frames."""
    for port, path in saves:
        result = load_node_result(manifests[port.node_id])
        artifact = result.outputs[port.port]
        path = path.expanduser().resolve()
        if path.suffix == ".json":
            measured = result.details.measured_outputs.get(port.port, {}) if result.details else {}
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, measured.get("report", measured), sort_keys=False)
            continue
        if isinstance(artifact, (ImageArtifact, MaskArtifact, VideoArtifact)):
            export_artifact(Path(artifact.path), path, replace=True)
            continue
        if isinstance(artifact, ImageBatchArtifact):
            files = {name: Path(image.path) for name, image in artifact.images.items()}
        elif isinstance(artifact, ImageSequenceArtifact):
            if path.suffix.lower() in (".apng", ".zip"):
                export_frame_sequence(artifact, path, replace=True)
                continue
            files = {f"{number}{Path(file).suffix}": Path(file) for number, file in enumerate(artifact.paths, 1)}
        else:
            raise ValueError(f"{port.node_id}.{port.port} is {artifact.type}, which is not a file")
        if path.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
            frames_overview(files).save(path)
        else:
            for name, file in files.items():
                export_artifact(file, path / name, replace=True)


def frames_overview(files: Mapping[str, Path]) -> Image.Image:
    """All images at one look: on a plain color, on one floor, with their names, and small ones enlarged."""
    images = []
    for file in files.values():
        with open_image(file) as image:
            images.append(image.convert("RGBA") if image_alpha(image) is not None else image.convert("RGB"))
    width, height = max(image.width for image in images), max(image.height for image in images)
    label, gap = 12, 4
    best = 0.0, 1
    for columns in range(1, len(images) + 1):
        rows = -(-len(images) // columns)
        scale = min((OVERVIEW_SIZE[0] / columns - gap) / width, (OVERVIEW_SIZE[1] / rows - gap - label) / height)
        best = max(best, (scale, columns), key=lambda choice: choice[0])
    scale, columns = best
    scale = min(int(scale), 8) if scale >= 1 else scale
    cell = max(1, round(width * scale)) + gap, max(1, round(height * scale)) + gap + label
    sheet = Image.new("RGB", (cell[0] * columns, cell[1] * -(-len(images) // columns)), (70, 90, 110))
    draw = ImageDraw.Draw(sheet)
    for index, (name, image) in enumerate(zip(files, images, strict=True)):
        x, y = index % columns * cell[0], index // columns * cell[1]
        size = max(1, round(image.width * scale)), max(1, round(image.height * scale))
        if size != image.size:
            image = image.resize(size, Image.Resampling.NEAREST if scale >= 1 else Image.Resampling.LANCZOS)
        place = x + (cell[0] - image.width) // 2, y + cell[1] - gap - image.height
        sheet.paste(image, place, image if image.mode == "RGBA" else None)
        draw.text((x + 2, y), Path(name).stem, (255, 255, 255))
    return sheet
