"""Publish timed frames as an original archive, animated GIF or transparent animated PNG."""
from __future__ import annotations

import json
from pathlib import Path
from typing import BinaryIO
import zipfile

import av
import numpy as np

from aigen.artifact_actions import atomic_export
from aigen.gif_export import export_gif
from aigen.image_io import open_image
from aigen.manifest_io import copy_sha256
from aigen.workflow_artifacts import ImageSequenceArtifact


def export_frame_sequence(artifact: ImageSequenceArtifact, destination: Path, *, replace: bool = False) -> Path:
    destination = destination.expanduser().resolve()
    suffix = destination.suffix.lower()
    if suffix == ".gif":
        return export_gif((artifact,), destination, replace=replace)
    if suffix not in (".zip", ".apng"):
        raise ValueError("Use .zip for original frames or .apng or .gif for a silent animation")
    if artifact.frame_sha256s is None:
        raise ValueError("frame sequence has no recorded checksums")
    with atomic_export(destination, replace=replace) as temporary:
        if suffix == ".apng":
            _write_apng(temporary, artifact)
            return destination
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
            names = []
            for index, (source, checksum) in enumerate(zip(artifact.paths, artifact.frame_sha256s, strict=True)):
                name = f"frame-{index:06d}{Path(source).suffix}"
                with Path(source).open("rb") as stream, archive.open(name, "w", force_zip64=True) as output:
                    if copy_sha256(stream, output) != checksum:
                        raise ValueError(f"frame changed since this result was recorded: {source}")
                names.append(name)
            audio = artifact.audio
            if audio is not None:
                name = f"audio-source{Path(audio.path).suffix}"
                with Path(audio.path).open("rb") as stream, archive.open(name, "w", force_zip64=True) as output:
                    if copy_sha256(stream, output) != audio.file_sha256:
                        raise ValueError(f"audio changed since this result was recorded: {audio.path}")
                audio = audio.model_copy(update={"path": name})
            archive.writestr("frames.json", json.dumps({
                "paths": names,
                "timeline": artifact.timeline.model_dump(mode="json") if artifact.timeline else None,
                "audio": audio.model_dump(mode="json") if audio else None,
            }, indent=2))
    return destination


def _write_apng(output: BinaryIO, frames: ImageSequenceArtifact) -> None:
    timeline = frames.timeline
    if timeline is None or len(frames.paths) < 2:
        raise ValueError("An animated PNG needs at least two timed frames. Use Time frames or export a ZIP")
    # The muxer infers durations from successive timestamps except for the final hold.
    options = {"plays": "0", "final_delay": str(timeline.time_base * timeline.durations[-1])}
    with av.open(output, mode="w", format="apng", options=options) as container:
        stream = container.add_stream("apng", rate=timeline.fps)
        stream.time_base = stream.codec_context.time_base = timeline.time_base
        stream.pix_fmt = "rgba"
        for pts, source, checksum in zip(timeline.pts, frames.paths, frames.frame_sha256s, strict=True):
            with open_image(Path(source), expected_sha256=checksum) as image:
                if pts == 0:
                    stream.width, stream.height = image.size
                elif image.size != (stream.width, stream.height):
                    raise ValueError("An animated PNG needs one canvas size. Use Fit frames before export")
                rgba = image if image.mode == "RGBA" else image.convert("RGBA")
                frame = av.VideoFrame.from_ndarray(np.asarray(rgba), format="rgba")
                frame.pts = pts
                frame.time_base = timeline.time_base
                container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
