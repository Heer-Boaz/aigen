from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from aigen.models.storage import WEIGHT_SUFFIXES, ModelStorage, open_model_storage
from aigen.progress import StatusReporter

HF_REPO_TYPES = frozenset({"model"})


@dataclass(frozen=True)
class ModelDownload:
    name: str
    repo_id: str
    local_path: str
    repo_type: str
    revision: str | None
    include: tuple[str, ...]
    exclude: tuple[str, ...]

    def to_json(self, models_root: Path, status: str) -> dict[str, Any]:
        return {
            "name": self.name,
            "repo_id": self.repo_id,
            "repo_type": self.repo_type,
            "revision": self.revision,
            "local_path": self.local_path,
            "local_dir": _local_dir(models_root, self.local_path).as_posix(),
            "status": status,
        }


@dataclass(frozen=True)
class ModelDownloadManifest:
    target_hardware: Mapping[str, Any]
    downloads: tuple[ModelDownload, ...]


@dataclass(frozen=True)
class ModelDownloadResult:
    models_root: str
    dry_run: bool
    target_hardware: Mapping[str, Any]
    downloads: tuple[Mapping[str, Any], ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "models_root": self.models_root,
            "dry_run": self.dry_run,
            "target_hardware": dict(self.target_hardware),
            "downloads": [dict(download) for download in self.downloads],
        }


class ModelDownloadError(RuntimeError):
    def to_json(self) -> dict[str, Any]:
        return {
            "status": "error",
            "error": self.__class__.__name__,
            "message": str(self),
        }


class ModelDownloadDependencyError(ModelDownloadError):
    pass


class ModelDownloadProcessError(ModelDownloadError):
    def __init__(self, repo_id: str, message: str) -> None:
        super().__init__(f"model download failed for {repo_id}: {message}")
        self.repo_id = repo_id

    def to_json(self) -> dict[str, Any]:
        payload = super().to_json()
        payload["repo_id"] = self.repo_id
        return payload


def load_download_manifest(manifest_path: Path) -> ModelDownloadManifest:
    with manifest_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return _manifest_from_json(data, manifest_path)


def download_models(
    manifest: ModelDownloadManifest,
    models_root: Path,
    *,
    dry_run: bool = False,
    progress: StatusReporter,
) -> ModelDownloadResult:
    root = models_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    downloads = []
    progress.phase("plan downloads" if dry_run else "download models")
    if dry_run:
        for download in manifest.downloads:
            downloads.append(download.to_json(root, "planned"))
            progress.step(f"planned {download.name}")
    else:
        with open_model_storage(root) as storage:
            for download in manifest.downloads:
                local_dir = _local_dir(root, download.local_path)
                progress.phase(f"download {download.name}")
                _download_from_hub(download, local_dir, storage)
                downloads.append(download.to_json(root, "downloaded"))
                progress.step(f"downloaded {download.name}")

    return ModelDownloadResult(
        models_root=root.as_posix(),
        dry_run=dry_run,
        target_hardware=manifest.target_hardware,
        downloads=tuple(downloads),
    )


def _manifest_from_json(data: Mapping[str, Any], manifest_path: Path) -> ModelDownloadManifest:
    return ModelDownloadManifest(
        target_hardware=dict(data.get("target_hardware", {})),
        downloads=tuple(_download_from_json(download, manifest_path) for download in data["downloads"]),
    )


def _download_from_json(data: Mapping[str, Any], manifest_path: Path) -> ModelDownload:
    repo_type = data.get("repo_type", "model")
    if repo_type not in HF_REPO_TYPES:
        raise ValueError(f"unsupported download.repo_type {repo_type}: {manifest_path}")
    local_path = data["local_path"]
    _local_dir(Path("/models"), local_path)

    return ModelDownload(
        name=data["name"],
        repo_id=data["repo_id"],
        local_path=local_path,
        repo_type=repo_type,
        revision=data.get("revision"),
        include=tuple(data.get("include", ())),
        exclude=tuple(data.get("exclude", ())),
    )


def _download_from_hub(download: ModelDownload, local_dir: Path, storage: ModelStorage) -> None:
    try:
        from huggingface_hub import HfApi, hf_hub_download
        from huggingface_hub.utils import filter_repo_objects
    except ImportError as exc:
        raise ModelDownloadDependencyError("model downloads require `pip install -e .` with huggingface_hub available") from exc

    try:
        info = HfApi().model_info(download.repo_id, revision=download.revision, files_metadata=True)
        siblings = filter_repo_objects(
            info.siblings,
            allow_patterns=list(download.include) or None,
            ignore_patterns=list(download.exclude) or None,
            key=lambda sibling: sibling.rfilename,
        )
        pending = defaultdict(list)
        for sibling in siblings:
            destination = _local_dir(local_dir, sibling.rfilename)
            checksum = sibling.lfs["sha256"] if sibling.lfs is not None else None
            if storage.matches(destination, sha256=checksum, git_blob=sibling.blob_id):
                if destination.suffix in WEIGHT_SUFFIXES:
                    shared = storage.find(storage.identity(destination)["sha256"], exclude=destination)
                    if shared is not None:
                        storage.link(shared, destination, checksum=storage.identity(destination)["sha256"])
                continue
            shared = storage.find(checksum) if checksum is not None and destination.suffix in WEIGHT_SUFFIXES else None
            if shared is not None:
                storage.link(shared, destination, checksum=checksum)
            else:
                key = ("sha256", checksum) if checksum is not None and destination.suffix in WEIGHT_SUFFIXES else ("path", sibling.rfilename)
                pending[key].append(sibling)

        if pending:
            # The Hub may copy cache hits over local_dir files. Never give it a live
            # model path: a fresh staging directory owns every download destination.
            with TemporaryDirectory(prefix=".download-", dir=storage.index_path.parent) as directory:
                with ThreadPoolExecutor(max_workers=8) as executor:
                    futures = {
                        executor.submit(
                            hf_hub_download,
                            repo_id=download.repo_id,
                            repo_type=download.repo_type,
                            revision=info.sha,
                            filename=group[0].rfilename,
                            local_dir=directory,
                        ): group
                        for group in pending.values()
                    }
                    for future in as_completed(futures):
                        group = futures[future]
                        sibling = group[0]
                        staged = Path(future.result())
                        checksum = sibling.lfs["sha256"] if sibling.lfs is not None else None
                        if not storage.matches(staged, sha256=checksum, git_blob=sibling.blob_id):
                            raise ValueError(f"downloaded model checksum mismatch: {sibling.rfilename}")
                        destination = _local_dir(local_dir, sibling.rfilename)
                        storage.publish(staged, destination)
                        for alias in group[1:]:
                            storage.link(destination, _local_dir(local_dir, alias.rfilename), checksum=checksum)
    except Exception as exc:
        raise ModelDownloadProcessError(download.repo_id, str(exc)) from exc


def _local_dir(models_root: Path, local_path: str) -> Path:
    path = Path(local_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"model download local_path must stay inside models_root: {local_path}")
    return models_root / path
