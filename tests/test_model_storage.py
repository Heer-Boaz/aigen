from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from aigen.models.storage import ModelStorageError, deduplicate_models, open_model_storage


class ModelStorageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def write(self, name: str, data: bytes | bytearray) -> Path:
        path = self.root / name
        path.write_bytes(data)
        return path

    def test_only_identical_files_can_share_storage(self):
        data = bytes(256 * 1024)
        a = self.write("a.bin", data)
        b = self.write("b.bin", data)
        # A single difference between the sampled regions must survive.
        other = bytearray(data)
        other[80 * 1024] = 1
        different = self.write("c.bin", other)
        with open_model_storage(self.root) as storage:
            deduplicate_models(storage, [self.root], min_bytes=1, dry_run=False)
        self.assertTrue(a.samefile(b))
        self.assertEqual(a.read_bytes(), data)
        self.assertEqual(different.read_bytes(), other)

    def test_source_changed_after_lookup_is_not_reused(self):
        source = self.write("source.safetensors", b"old weights")
        target = self.write("target.safetensors", b"target data")
        with open_model_storage(self.root) as storage:
            checksum = storage.identity(source)["sha256"]
            source.write_bytes(b"new weights")
            with self.assertRaises(ModelStorageError):
                storage.link(source, target, checksum=checksum)
        self.assertEqual(target.read_bytes(), b"target data")
