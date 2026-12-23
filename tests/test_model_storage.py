from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from aigen.models.downloads import (
    ModelDownload, ModelDownloadManifest, ModelDownloadProcessError, download_models,
)
from aigen.models.storage import ModelStorageError, deduplicate_models, open_model_storage


def sibling(name: str, data: bytes, *, lfs: bool = True):
    return SimpleNamespace(
        rfilename=name, size=len(data),
        lfs={"sha256": hashlib.sha256(data).hexdigest()} if lfs else None,
        blob_id=hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest(),
    )


def manifest(path: str = "example/model", *, include=(), exclude=()):
    return ModelDownloadManifest({}, (
        ModelDownload("example", "example/model", path, "model", "moving-branch", include, exclude),
    ))


class ModelStorageTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.progress = Mock()

    def write(self, relative: str, data: bytes) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def network(self, files: dict[str, bytes], *, lfs: bool = True):
        info = SimpleNamespace(sha="a" * 40, siblings=[sibling(name, data, lfs=lfs) for name, data in files.items()])
        def transfer(**kwargs):
            self.assertEqual(kwargs["revision"], info.sha)
            target = Path(kwargs["local_dir"]) / kwargs["filename"]
            self.assertTrue(Path(kwargs["local_dir"]).name.startswith(".download-"))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(files[kwargs["filename"]])
            return str(target)
        return patch("huggingface_hub.HfApi", return_value=Mock(model_info=Mock(return_value=info))), patch(
            "huggingface_hub.hf_hub_download", side_effect=transfer,
        )

    def test_download_update_does_not_modify_other_hardlinks(self):
        alias = self.write("other/weights.safetensors", b"old weights")
        live = self.root / "example/model/weights.safetensors"
        live.parent.mkdir(parents=True)
        os.link(alias, live)
        api, transfer = self.network({"weights.safetensors": b"new weights"})
        with api, transfer:
            download_models(manifest(), self.root, progress=self.progress)
        self.assertEqual(alias.read_bytes(), b"old weights")
        self.assertEqual(live.read_bytes(), b"new weights")
        self.assertFalse(alias.samefile(live))

    def test_download_failure_preserves_published_model_and_alias(self):
        alias = self.write("other/weights.safetensors", b"old weights")
        live = self.root / "example/model/weights.safetensors"
        live.parent.mkdir(parents=True)
        os.link(alias, live)
        api, _ = self.network({"weights.safetensors": b"new weights"})
        with api, patch("huggingface_hub.hf_hub_download", side_effect=OSError("transfer failed")):
            with self.assertRaises(ModelDownloadProcessError):
                download_models(manifest(), self.root, progress=self.progress)
        self.assertEqual(live.read_bytes(), b"old weights")
        self.assertTrue(alias.samefile(live))
        self.assertEqual(list(self.root.glob(".download-*")), [])

    def test_wrong_download_content_is_never_published(self):
        live = self.write("example/model/weights.safetensors", b"old weights")
        api, _ = self.network({"weights.safetensors": b"new weights"})
        def corrupt(**kwargs):
            target = Path(kwargs["local_dir"]) / kwargs["filename"]
            target.write_bytes(b"bad weights")
            return str(target)
        with api, patch("huggingface_hub.hf_hub_download", side_effect=corrupt):
            with self.assertRaisesRegex(ModelDownloadProcessError, "checksum mismatch"):
                download_models(manifest(), self.root, progress=self.progress)
        self.assertEqual(live.read_bytes(), b"old weights")

    def test_cross_repo_reuse_and_repeat_need_no_transfer_or_hash(self):
        source = self.write("first/model/weights.safetensors", b"same weights")
        with open_model_storage(self.root) as storage:
            storage.identity(source)
        api, transfer = self.network({"weights.safetensors": b"same weights"})
        with api, transfer as network:
            download_models(manifest(), self.root, progress=self.progress)
            network.assert_not_called()
        destination = self.root / "example/model/weights.safetensors"
        self.assertTrue(source.samefile(destination))
        api, transfer = self.network({"weights.safetensors": b"same weights"})
        with api, transfer as network, patch("aigen.models.storage.sha256_file", side_effect=AssertionError("unnecessary hash")):
            download_models(manifest(), self.root, progress=self.progress)
            network.assert_not_called()
            with open_model_storage(self.root) as storage:
                storage.identity(source)
                storage.identity(destination)

    def test_new_identical_files_are_linked_during_publication(self):
        files = {"a.safetensors": b"same weights", "b.safetensors": b"same weights"}
        api, transfer = self.network(files)
        with api, transfer as network:
            download_models(manifest(), self.root, progress=self.progress)
            self.assertEqual(network.call_count, 1)
        self.assertTrue((self.root / "example/model/a.safetensors").samefile(self.root / "example/model/b.safetensors"))
        index = json.loads((self.root / ".storage-index.json").read_text())["files"]
        self.assertFalse(any(".download-" in path for path in index))

    def test_regular_git_files_and_manifest_filters(self):
        files = {"config.json": b'{"test":1}', "ignore.json": b'{}', "README.md": b"docs"}
        api, transfer = self.network(files, lfs=False)
        with api, transfer as network:
            download_models(manifest(include=("*.json",), exclude=("ignore.json",)), self.root, progress=self.progress)
            self.assertEqual(network.call_count, 1)
        live = self.root / "example/model/config.json"
        self.assertEqual(live.read_bytes(), files["config.json"])
        api, transfer = self.network({"config.json": files["config.json"]}, lfs=False)
        with api, transfer as network, patch("aigen.models.storage.sha256_file", side_effect=AssertionError("unnecessary hash")):
            download_models(manifest(), self.root, progress=self.progress)
            network.assert_not_called()

    def test_stale_source_is_not_reused_even_with_preserved_mtime(self):
        source = self.write("source.safetensors", b"old weights")
        with open_model_storage(self.root) as storage:
            checksum = storage.identity(source)["sha256"]
        before = source.stat()
        source.write_bytes(b"bad weights")
        os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
        with open_model_storage(self.root) as storage:
            self.assertIsNone(storage.find(checksum))

    def test_missing_source_is_removed_from_index(self):
        source = self.write("source.safetensors", b"old weights")
        with open_model_storage(self.root) as storage:
            checksum = storage.identity(source)["sha256"]
        source.unlink()
        with open_model_storage(self.root) as storage:
            self.assertIsNone(storage.find(checksum))
            self.assertNotIn(str(source), storage.files)

    def test_missing_scan_root_is_an_error(self):
        with open_model_storage(self.root) as storage:
            with self.assertRaisesRegex(ModelStorageError, "scan directory does not exist"):
                deduplicate_models(storage, [self.root / "missing"], min_bytes=1, dry_run=False)

    def test_dedup_dry_run_and_apply_preserve_paths_and_distinct_models(self):
        data = b"same weights"
        a = self.write("first/a.safetensors", data)
        b = self.write("second/b.safetensors", data)
        different = self.write("third/c.safetensors", b"diff weights")
        config = self.write("config.json", data)
        with open_model_storage(self.root, save=False) as storage:
            plan = deduplicate_models(storage, [self.root], min_bytes=1, dry_run=True)
        self.assertEqual(plan["reclaimable_bytes"], len(data))
        self.assertFalse(a.samefile(b))
        with open_model_storage(self.root) as storage:
            result = deduplicate_models(storage, [self.root, self.root / "first"], min_bytes=1, dry_run=False)
        self.assertEqual(result["reclaimable_bytes"], len(data))
        self.assertTrue(a.samefile(b))
        self.assertFalse(a.samefile(different))
        self.assertFalse(a.samefile(config))
        with open_model_storage(self.root) as storage, patch("aigen.models.storage.sha256_file", side_effect=AssertionError("unnecessary hash")):
            self.assertEqual(deduplicate_models(storage, [self.root], min_bytes=1, dry_run=False)["groups"], [])
            storage.identity(a)
            storage.identity(b)

    def test_dedup_replaces_all_aliases_and_counts_allocation_once(self):
        a = self.write("a.safetensors", b"same weights")
        b = self.write("b.safetensors", b"same weights")
        alias = self.root / "c.safetensors"
        os.link(b, alias)
        with open_model_storage(self.root) as storage:
            result = deduplicate_models(storage, [self.root], min_bytes=1, dry_run=False)
        self.assertEqual(result["reclaimable_bytes"], len(b"same weights"))
        self.assertTrue(a.samefile(b))
        self.assertTrue(a.samefile(alias))

    def test_failed_link_keeps_destination_intact(self):
        a = self.write("a.safetensors", b"same weights")
        b = self.write("b.safetensors", b"same weights")
        before = b.stat().st_ino
        with open_model_storage(self.root) as storage, patch("aigen.models.storage.os.link", side_effect=OSError("cross device")):
            with self.assertRaises(OSError):
                storage.link(a, b, checksum=hashlib.sha256(b"same weights").hexdigest())
        self.assertEqual(b.stat().st_ino, before)
        self.assertEqual(b.read_bytes(), b"same weights")

    def test_replaced_source_is_not_certified_with_old_checksum(self):
        source = self.write("source.safetensors", b"old weights")
        target = self.write("target.safetensors", b"target data")
        replacement = self.write("replacement", b"new weights")
        link = os.link
        def replace_then_link(src, dst):
            os.replace(replacement, source)
            link(src, dst)
        with open_model_storage(self.root) as storage, patch("aigen.models.storage.os.link", side_effect=replace_then_link):
            with self.assertRaisesRegex(ModelStorageError, "changed while linking"):
                storage.link(source, target, checksum=hashlib.sha256(b"old weights").hexdigest())
        self.assertEqual(target.read_bytes(), b"target data")
        self.assertEqual(list(self.root.glob("*.link")), [])

    def test_source_changed_after_lookup_is_not_reused(self):
        source = self.write("source.safetensors", b"old weights")
        target = self.write("target.safetensors", b"target data")
        with open_model_storage(self.root) as storage:
            checksum = storage.identity(source)["sha256"]
            self.assertEqual(storage.find(checksum), source)
            source.write_bytes(b"new weights")
            with self.assertRaisesRegex(ModelStorageError, "changed before linking"):
                storage.link(source, target, checksum=checksum)
        self.assertEqual(target.read_bytes(), b"target data")

    def test_model_provenance_survives_hardlink_consolidation(self):
        from aigen.model_artifacts import ModelArtifactComponent, build_model_artifact_provenance
        a = self.write("a.safetensors", b"same weights")
        b = self.write("b.safetensors", b"same weights")
        components = (ModelArtifactComponent("model", self.root, (a, b)),)
        before = build_model_artifact_provenance(components)
        with open_model_storage(self.root) as storage:
            deduplicate_models(storage, [self.root], min_bytes=1, dry_run=False)
        self.assertEqual(before, build_model_artifact_provenance(components))

    def test_cli_dry_run_and_result(self):
        from aigen.cli import main
        self.write("a.safetensors", b"same weights")
        self.write("b.safetensors", b"same weights")
        output = io.StringIO()
        with patch("sys.stdout", output):
            code = main(["models", "deduplicate", "--models-root", str(self.root), "--min-size-mib", "0", "--dry-run"])
        self.assertEqual(code, 0)
        result = json.loads(output.getvalue())
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["reclaimable_bytes"], len(b"same weights"))


if __name__ == "__main__":
    unittest.main()
