"""Image directory bindings and export planning for workflow execution."""
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
import re
from uuid import uuid4

from PIL import Image

from aigen.artifact_actions import atomic_export, export_artifact
from aigen.image_io import IMAGE_EXTENSIONS, image_alpha, open_image
from aigen.manifest_io import sha256_file
from aigen.workflow_artifacts import ImageArtifact, ImageBatchArtifact
from aigen.workflow_graph import (
    ExportGifConfig, ImageExportConfig, ImageExportNode, ImageSourceNode, NodePortRef, WorkflowConnection,
    WorkflowGraph, node_definition,
)


def bind_directories(
    graph: WorkflowGraph, targets: tuple[str, ...] | None, *, input_dir: Path | None,
    output_dir: Path | None, source: str | None,
) -> tuple[WorkflowGraph, tuple[str, ...] | None]:
    """Apply run-only bindings. An ordinary image endpoint can also be exported."""
    scope = set(graph.execution_scope(targets))
    nodes = list(graph.nodes)
    wires = graph.connections
    if input_dir is not None:
        sources = [n for n in nodes if n.id in scope and isinstance(n, ImageSourceNode)]
        if source is not None:
            sources = [n for n in sources if n.id == source]
        elif len(sources) > 1:
            sources = [n for n in sources if n.config.mode == "directory"]
        if len(sources) != 1:
            raise ValueError("Select one image source using --source")
        node = sources[0]
        config = node.config.model_copy(update={"path": str(input_dir.expanduser().resolve()), "mode": "directory"})
        nodes[nodes.index(node)] = node.model_copy(update={"config": config})
    elif source is not None:
        raise ValueError("--source requires --input-dir")
    if output_dir is not None:
        endpoints = graph.execution_targets(targets)
        if len(endpoints) != 1 or not node_definition(graph.node(endpoints[0]).kind).output("image"):
            raise ValueError("Select one image output using --target")
        endpoint = graph.node(endpoints[0])
        path = str(output_dir.expanduser().resolve())
        if isinstance(endpoint, ImageExportNode):
            config = endpoint.config.model_copy(update={"path": path})
            nodes[nodes.index(endpoint)] = endpoint.model_copy(update={"config": config})
        else:
            key = f"export-{uuid4().hex}"
            nodes.append(ImageExportNode(id=key, title="Image Export", config=ImageExportConfig(path=path)))
            wires += (WorkflowConnection(id=key, source=NodePortRef(node_id=endpoint.id, port="image"),
                                         target=NodePortRef(node_id=key, port="image")),)
            targets = (key,)
    return WorkflowGraph(workflow_id=graph.workflow_id, name=graph.name, nodes=tuple(nodes), connections=wires), targets


def _numeric_order(name: str) -> tuple[list[str | tuple[int, str]], str]:
    """Frame 2 comes before frame 10."""
    parts = re.split(r"([0-9]+)", name)
    parts[1::2] = [(int(digits), digits) for digits in parts[1::2]]
    return parts, name


def directory_names(directory: Path, pattern: str) -> tuple[str, ...]:
    names = tuple(sorted((p.name for p in directory.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
                          and fnmatchcase(p.name, pattern) and p.is_file()), key=_numeric_order))
    if not names:
        raise ValueError(f"No supported images matching {pattern!r} in {directory}")
    return names


@dataclass(frozen=True)
class CompiledImageExport:
    directory: Path
    filenames: tuple[str, ...]
    replace: bool


def export_directory(path: str, base: Path, label: str) -> Path:
    if not path.strip():
        raise ValueError(f"{label} needs an output directory")
    directory = (base / Path(path).expanduser()).resolve()
    if directory.exists() and not directory.is_dir():
        raise ValueError(f"Not an output directory: {directory}")
    return directory


def _reserve(directory: Path, name: str, suffix: str, replace: bool, reserved: set[Path]) -> str:
    if not name or name in (".", "..") or Path(name).name != name or "\\" in name:
        raise ValueError(f"Invalid export filename: {name!r}")
    extension = Path(name).suffix.lower()
    if extension in IMAGE_EXTENSIONS or extension == suffix:
        name = str(Path(name).with_suffix(suffix))
    else:
        name += suffix
    destination = directory / name
    if destination in reserved:
        raise ValueError(f"Duplicate export filename: {destination}")
    if not replace and (destination.exists() or destination.is_symlink()):
        raise ValueError(f"Output already exists: {destination}")
    reserved.add(destination)
    return name


def plan_gif_export(config: ExportGifConfig, base: Path, reserved: set[Path]) -> ExportGifConfig:
    directory = export_directory(config.path, base, "Export GIF")
    filename = _reserve(directory, config.filename, ".gif", config.replace, reserved)
    return config.model_copy(update={"path": str(directory), "filename": filename})


def plan_export(config: ImageExportConfig, names: tuple[str, ...], base: Path,
                reserved: set[Path]) -> CompiledImageExport:
    directory = export_directory(config.path, base, "Image Export")
    filenames = []
    for original in names:
        stem = Path(original).stem
        suffix = Path(original).suffix if config.format == "original" else "." + config.format
        name = config.filename.replace("{stem}", stem).replace("{original_name}", original)
        filenames.append(_reserve(directory, name, suffix, config.replace, reserved))
    return CompiledImageExport(directory, tuple(filenames), config.replace)


def _export(image: ImageArtifact, destination: Path, replace: bool) -> ImageArtifact:
    path = Path(image.path)
    suffix = destination.suffix.lower()
    if path.suffix.lower() == suffix:
        checksum = image.content_sha256 or image.identity
        export_artifact(path, destination, expected_sha256=checksum, replace=replace)
    else:
        with open_image(path) as pixels:
            if suffix in (".bmp", ".jpg", ".jpeg"):
                alpha = image_alpha(pixels)
                if alpha is not None and alpha.getextrema()[0] < 255:
                    raise ValueError(f"Cannot export transparency to {destination}")
                if pixels.mode != "RGB":
                    pixels = pixels.convert("RGB")
            options = {"lossless": True} if suffix == ".webp" else {}
            with atomic_export(destination, replace=replace) as dst:
                pixels.save(dst, format=Image.registered_extensions()[suffix], **options)
        checksum = sha256_file(destination)
    return ImageArtifact(path=str(destination), identity=checksum, content_sha256=checksum)


def export_images(config: CompiledImageExport, value: ImageArtifact | ImageBatchArtifact) -> dict[str, ImageArtifact]:
    images = value.images.values() if isinstance(value, ImageBatchArtifact) else (value,)
    return {name: _export(image, config.directory / name, config.replace)
            for name, image in zip(config.filenames, images, strict=True)}
