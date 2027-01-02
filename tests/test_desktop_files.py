import csv
import unittest
from base64 import urlsafe_b64encode
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.verify_desktop import verify


def hashed(name, data):
    digest = urlsafe_b64encode(sha256(data).digest()).decode("ascii").rstrip("=")
    return name, "sha256=" + digest, str(len(data))


class DesktopFileTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.env = Path(temp.name) / "env"
        self.site = self.env / "lib/python3.14/site-packages"
        self.info = "test_pkg-1.0.dist-info"
        self.expected = {"test-pkg": "1.0"}
        self.rows = []
        self.add_file(self.info + "/METADATA", b"Name: Test_Pkg\nVersion: 1.0\n")

    def add_file(self, name, data, *, digest=True):
        path = self.site / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.rows.append(hashed(name, data) if digest else (name, "", ""))
        return path

    def check(self, sources=None):
        record = self.info + "/RECORD"
        with (self.site / record).open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(self.rows + [(record, "", "")])
        return verify(self.env, self.expected, sources)

    def test_hashes_whole_install_including_entry_point_and_native_libraries(self):
        self.add_file("test_pkg/data,1.txt", b"sample")
        self.add_file("test_pkg/extension.so", b"test")
        self.add_file("test_pkg/libexample.so.1", b"library")
        self.add_file("../../../bin/test-pkg", b"entry point")
        self.add_file("test_pkg/__pycache__/mod.pyc", b"cache", digest=False)
        result = self.check()
        self.assertEqual(result["distributions"], 1)
        self.assertEqual(result["checked"], 5)
        self.assertEqual(result["native"], 2)
        for key in ("inventory_errors", "unhashed", "untracked", "missing", "unsafe", "mismatched"):
            self.assertEqual(result[key], 0, key)

    def test_same_size_edit_and_missing_file_are_distinct(self):
        self.add_file("test_pkg/mod.py", b"abc").write_bytes(b"xyz")
        self.add_file("test_pkg/data.txt", b"lost").unlink()
        result = self.check()
        self.assertEqual(result["mismatched"], 1)
        self.assertEqual(result["missing"], 1)

    def test_unhashed_and_untracked_files_exclude_bytecode_and_record(self):
        self.add_file("test_pkg/unchecked.py", b"data", digest=False)
        (self.site / "extra.py").write_bytes(b"extra")
        (self.site / "extra.pyc").write_bytes(b"cache")
        result = self.check()
        self.assertEqual(result["unhashed"], 1)
        self.assertEqual(result["untracked"], 1)

    def test_outside_path_symlink_and_directory_do_not_enter_hash_checks(self):
        (self.env.parent / "outside").write_bytes(b"x")
        (self.site / "alias").symlink_to(self.site / self.info / "METADATA")
        (self.site / "folder").mkdir()
        for name in ("../../../../outside", "alias", "folder"):
            self.rows.append(hashed(name, b"x"))
        result = self.check()
        self.assertGreaterEqual(result["unsafe"], 3)
        self.assertEqual(result["checked"], 1)
        self.assertEqual(result["mismatched"], 0)

    def test_inventory_rejects_wrong_version_missing_or_extra_distribution(self):
        for expected in ({"test-pkg": "2.0"}, {**self.expected, "missing": "1.0"}, {}):
            with self.subTest(expected=expected):
                self.expected = expected
                self.assertGreater(self.check()["inventory_errors"], 0)

    def test_startup_hook_is_hashed_without_execution(self):
        marker = self.env / "executed"
        hook = f"import pathlib; pathlib.Path({str(marker)!r}).touch()\n"
        self.add_file("test.pth", hook.encode("utf-8"))
        self.assertEqual(self.check()["checked"], 2)
        self.assertEqual(verify(self.env, self.expected, hooks=[])["startup_errors"], 1)
        self.assertEqual(verify(self.env, self.expected, hooks=["test.pth"])["startup_errors"], 0)
        self.assertFalse(marker.exists())

    def test_source_sample_catches_a_matching_change_to_file_and_record(self):
        samples = {"shim.py": sha256(b"original").hexdigest()}
        self.add_file("shim.py", b"original")
        self.assertEqual(self.check(samples)["source_errors"], 0)
        self.rows.pop()
        self.add_file("shim.py", b"edited")
        result = self.check(samples)
        self.assertEqual(result["mismatched"], 0)
        self.assertEqual(result["source_errors"], 1)

    def test_duplicate_record_and_absolute_path_cannot_pass(self):
        path = self.add_file("module.py", b"data")
        self.rows.append(self.rows[-1])
        self.rows.append(hashed(str(path), b"data"))
        result = self.check()
        self.assertEqual(result["unsafe"], 1)
        self.assertEqual(result["inventory_errors"], 1)
