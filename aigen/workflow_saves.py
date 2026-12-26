"""Settings and results of a workflow by name, for the command line and for scripts."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from PIL import Image, ImageDraw
from pydantic import ValidationError

from aigen.artifact_actions import atomic_export, export_artifact
from aigen.frame_export import export_frame_sequence
from aigen.image_io import frame_size, open_image, oriented_image_size, resampling_pixels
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
        suffix = path.suffix.lower()
        if suffix == ".json":
            measured = result.details.measured_outputs.get(port.port, {}) if result.details else {}
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, measured.get("report", measured), sort_keys=False)
            continue
        if isinstance(artifact, (ImageArtifact, MaskArtifact, VideoArtifact)):
            export_artifact(Path(artifact.path), path, expected_sha256=artifact.content_sha256, replace=True)
            continue
        if isinstance(artifact, ImageBatchArtifact):
            files = {name: Path(image.path) for name, image in artifact.images.items()}
            checksums = tuple(image.content_sha256 for image in artifact.images.values())
        elif isinstance(artifact, ImageSequenceArtifact):
            if suffix in (".apng", ".zip"):
                export_frame_sequence(artifact, path, replace=True)
                continue
            files = {f"{number}{Path(file).suffix}": Path(file) for number, file in enumerate(artifact.paths, 1)}
            checksums = artifact.frame_sha256s
        else:
            raise ValueError(f"{port.node_id}.{port.port} is {artifact.type}, which is not a file")
        if suffix:
            image_format = Image.registered_extensions().get(suffix)
            if image_format not in Image.SAVE:
                raise ValueError(f"Unknown overview format {suffix}. Use an image extension such as .png")
            overview = frames_overview(files, checksums=checksums, upright=isinstance(artifact, ImageSequenceArtifact))
            with atomic_export(path, replace=True) as output:
                overview.save(output, format=image_format)
        else:
            for index, (name, file) in enumerate(files.items()):
                checksum = checksums[index] if checksums is not None else None
                export_artifact(file, path / name, expected_sha256=checksum, replace=True)


def frames_overview(files: Mapping[str, Path], *, checksums: Sequence[str | None] | None = None,
                    upright: bool = True) -> Image.Image:
    """All images at one look: on a plain color, on one floor, with their names, and small ones enlarged."""
    # Keep one decoded source beside the fixed-size overview. Raw image batches may have EXIF orientation.
    width = height = 0
    for file in files.values():
        if upright:
            w, h = frame_size(file)
        else:
            with Image.open(file) as header:
                w, h = oriented_image_size(header)
        width, height = max(width, w), max(height, h)
    label, gap = 12, 4
    best = 0.0, 1
    for columns in range(1, len(files) + 1):
        rows = -(-len(files) // columns)
        scale = min((OVERVIEW_SIZE[0] / columns - gap) / width, (OVERVIEW_SIZE[1] / rows - gap - label) / height)
        if scale > best[0]:
            best = scale, columns
    scale, columns = best
    scale = min(int(scale), 8) if scale >= 1 else scale
    cell = max(1, round(width * scale)) + gap, max(1, round(height * scale)) + gap + label
    sheet = Image.new("RGB", (cell[0] * columns, cell[1] * -(-len(files) // columns)), (70, 90, 110))
    draw = ImageDraw.Draw(sheet)
    for index, (name, file) in enumerate(files.items()):
        x, y = index % columns * cell[0], index // columns * cell[1]
        checksum = checksums[index] if checksums is not None else None
        with open_image(file, expected_sha256=checksum) as image:
            image = resampling_pixels(image)
            size = max(1, round(image.width * scale)), max(1, round(image.height * scale))
            if size != image.size:
                image = image.resize(size, Image.Resampling.NEAREST if scale >= 1 else Image.Resampling.LANCZOS)
            place = x + (cell[0] - image.width) // 2, y + cell[1] - gap - image.height
            sheet.paste(image, place, image if image.mode == "RGBA" else None)
        draw.text((x + 2, y), Path(name).stem, (255, 255, 255))
    return sheet
