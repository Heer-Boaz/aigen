from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from filelock import FileLock

from aigen.manifest_io import atomic_write_json, sha256_file


WEIGHT_SUFFIXES = frozenset({".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".onnx", ".gguf"})


class ModelStorageError(RuntimeError):
    pass


def _signature(stat: os.stat_result) -> list[int]:
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


@contextmanager
def open_model_storage(root: Path, *, save: bool = True):
    """Serialize model publication and persist only file identities, never payloads."""
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / ".storage.lock"):
        storage = ModelStorage(root)
        try:
            yield storage
        finally:
            if save:
                atomic_write_json(storage.index_path, {"files": storage.files})


class ModelStorage:
    def __init__(self, root: Path):
        self.index_path = root / ".storage-index.json"
        self.files: dict[str, dict] = (
            json.loads(self.index_path.read_text())["files"] if self.index_path.exists() else {}
        )

    def identity(self, path: Path) -> dict:
        signature = _signature(path.stat())
        record = self.files.get(str(path))
        if record is None or record["stat"] != signature:
            checksum = sha256_file(path)
            if _signature(path.stat()) != signature:
                raise ModelStorageError(f"model file changed while hashing: {path}")
            record = {"stat": signature, "sha256": checksum}
            self.files[str(path)] = record
        return record

    def matches(self, path: Path, *, sha256: str | None, git_blob: str | None) -> bool:
        if not path.is_file():
            return False
        record = self.identity(path)
        if sha256 is not None:
            return record["sha256"] == sha256
        if "git_blob" not in record:
            digest = hashlib.sha1(f"blob {record['stat'][2]}\0".encode())
            with path.open("rb") as stream:
                hashlib.file_digest(stream, lambda: digest)
            if _signature(path.stat()) != record["stat"]:
                raise ModelStorageError(f"model file changed while hashing: {path}")
            record["git_blob"] = digest.hexdigest()
        return record["git_blob"] == git_blob

    def find(self, checksum: str, *, exclude: Path | None = None) -> Path | None:
        for name, record in tuple(self.files.items()):
            path = Path(name)
            if path == exclude or path.suffix not in WEIGHT_SUFFIXES or record["sha256"] != checksum:
                continue
            if not path.is_file():
                del self.files[name]
            elif self.identity(path)["sha256"] == checksum:
                return path
        return None

    def link(self, source: Path, destination: Path, *, checksum: str) -> None:
        record = self.identity(source)
        if record["sha256"] != checksum:
            raise ModelStorageError(f"model file changed before linking: {source}")
        if destination.is_file() and source.samefile(destination):
            self.files[str(destination)] = dict(record)
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.link")
        try:
            os.link(source, temporary)
            # A checkpoint writer outside this lock can atomically replace source.
            # Certify the inode we actually linked, before publishing any alias.
            if _signature(temporary.stat())[:4] != record["stat"][:4]:
                raise ModelStorageError(f"model file changed while linking: {source}")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        # Creating a link changes ctime for every alias of this inode.
        signature = _signature(destination.stat())
        for alias in self.files.values():
            if alias["stat"][:2] == signature[:2]:
                alias["stat"] = signature
        self.files[str(destination)] = {**record, "stat": signature}

    def publish(self, staged: Path, destination: Path) -> None:
        record = self.identity(staged)
        shared = self.find(record["sha256"], exclude=staged) if destination.suffix in WEIGHT_SUFFIXES else None
        if shared is not None:
            self.link(shared, destination, checksum=record["sha256"])
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, destination)
            self.files[str(destination)] = {**record, "stat": _signature(destination.stat())}
        self.files.pop(str(staged), None)


def _sample(path: Path, size: int) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for offset in (0, max(0, size // 2 - 32768), max(0, size - 65536)):
            stream.seek(offset)
            digest.update(stream.read(65536))
    return digest.digest()


def deduplicate_models(
    storage: ModelStorage, roots: list[Path], *, min_bytes: int, dry_run: bool,
) -> dict:
    # Group by filesystem, size and inode before reading any model payloads.
    sizes: dict[tuple[int, int], dict[int, list[Path]]] = defaultdict(lambda: defaultdict(list))
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            raise ModelStorageError(f"model scan directory does not exist: {root}")
        for directory, dirs, files in os.walk(root.resolve()):
            dirs[:] = sorted(name for name in dirs if not name.startswith("."))
            for name in sorted(files):
                path = Path(directory) / name
                if path in seen or path.suffix not in WEIGHT_SUFFIXES or path.is_symlink():
                    continue
                seen.add(path)
                stat = path.stat()
                if stat.st_size >= min_bytes:
                    sizes[stat.st_dev, stat.st_size][stat.st_ino].append(path)
    groups = []
    for (_, size), inodes in sizes.items():
        if len(inodes) < 2:
            continue
        samples: dict[bytes, list[list[Path]]] = defaultdict(list)
        for aliases in inodes.values():
            samples[_sample(aliases[0], size)].append(aliases)
        for candidates in samples.values():
            if len(candidates) < 2:
                continue
            contents: dict[str, list[list[Path]]] = defaultdict(list)
            for aliases in candidates:
                contents[storage.identity(aliases[0])["sha256"]].append(aliases)
            for checksum, duplicates in contents.items():
                source = duplicates[0][0]
                for aliases in duplicates[1:]:
                    stat = aliases[0].stat()
                    reclaimed = size if stat.st_nlink == len(aliases) else 0
                    groups.append({
                        "source": str(source), "paths": [str(path) for path in aliases],
                        "sha256": checksum, "reclaimable_bytes": reclaimed,
                    })
                    if not dry_run:
                        for path in aliases:
                            storage.link(source, path, checksum=checksum)
    return {
        "dry_run": dry_run, "groups": groups,
        "reclaimable_bytes": sum(group["reclaimable_bytes"] for group in groups),
    }
