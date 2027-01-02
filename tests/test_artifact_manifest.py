import json
import unittest
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from guarded_lattice_pruning import artifact_manifest
from guarded_lattice_pruning.artifact_manifest import verify_artifact_manifest


def _entry(path, role, content):
    return dict(path=path, role=role, size_bytes=len(content), sha256=sha256(content).hexdigest())


class ArtifactManifestTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "stage"
        self.manifest = Path(temp.name) / "review.json"
        # Approve fixed opaque bytes independently of the files in stage.
        self.approval = dict(
            kind="model", source="example/tiny", revision="1234abcd" * 5,
            license="Apache-2.0", license_review="review/model/1",
            limits=dict(max_files=2, max_file_bytes=3, max_total_bytes=5),
            files=[
                _entry("weights/model.safetensors", "weights", b"abc"),
                _entry("config.json", "config", b"xy"),
            ],
        )
        self.weights = self.root / "weights/model.safetensors"
        self.config = self.root / "config.json"
        self.weights.parent.mkdir(parents=True)
        self.weights.write_bytes(b"abc")
        self.config.write_bytes(b"xy")

    def verify(self, *, kind="model", raw=None, pin=None):
        if raw is None:
            raw = json.dumps(self.approval).encode()
        if pin is None:
            pin = sha256(raw).hexdigest()
        self.manifest.write_bytes(raw)
        return verify_artifact_manifest(self.root, self.manifest, kind=kind, trusted_sha256=pin)

    def test_exact_limits_and_immutable_snapshot(self):
        raw = json.dumps(self.approval).encode()
        result = self.verify(raw=raw)
        self.assertEqual(result.manifest_sha256, sha256(raw).hexdigest())
        for field in ("kind", "source", "revision", "license", "license_review"):
            self.assertEqual(getattr(result, field), self.approval[field])
        self.assertEqual(result.limits._asdict(), self.approval["limits"])
        self.assertEqual(result.total_bytes, 5)
        self.assertIsInstance(result.files, tuple)
        self.assertEqual([f._asdict() for f in result.files], self.approval["files"][::-1])
        with self.assertRaises(AttributeError):
            result.files[0].role = "weights"

    def test_manifest_requires_an_external_pin(self):
        pin = sha256(json.dumps(self.approval).encode()).hexdigest()
        self.weights.write_bytes(b"bad")
        self.approval["files"][0] = _entry("weights/model.safetensors", "weights", b"bad")
        with self.assertRaisesRegex(ValueError, "trusted"):
            self.verify(pin=pin)
        self.manifest = self.root / "review.json"
        with self.assertRaisesRegex(ValueError, "outside"):
            self.verify()

    def test_external_manifest_must_be_a_regular_file_without_links(self):
        pin = self.verify().manifest_sha256
        alias = self.manifest.with_name("alias.json")
        for link in (alias.symlink_to, alias.hardlink_to):
            link(self.manifest)
            with self.subTest(link=link.__name__), self.assertRaises(ValueError):
                verify_artifact_manifest(self.root, alias, kind="model", trusted_sha256=pin)
            alias.unlink()

    def test_dataset_approval_and_roles_are_separate(self):
        with self.assertRaises(ValueError):
            self.verify(kind="dataset")
        self.approval.update(kind="dataset", license_review="review/data/2")
        with self.assertRaises(ValueError):
            self.verify(kind="dataset")
        self.config.rename(self.root / "queries.jsonl")
        self.weights.rename(self.weights.parent / "test.tsv")
        self.approval["files"] = [
            _entry("queries.jsonl", "queries", b"xy"),
            _entry("weights/test.tsv", "qrels", b"abc"),
        ]
        self.assertEqual(self.verify(kind="dataset").license_review, "review/data/2")
        with self.assertRaises(ValueError):
            self.verify()
        self.approval["kind"] = "model"
        with self.assertRaises(ValueError):
            self.verify()

    def test_source_full_commit_and_rights_required(self):
        for field, value in (
            ("revision", "main"), ("revision", "v1.0"), ("revision", "deadbeef"),
            ("revision", "0" * 40), ("revision", "g" * 40), ("source", " "),
            ("license", None), ("license_review", "  "), ("license_review", True),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.verify(raw=json.dumps(self.approval | {field: value}).encode())
        del self.approval["license_review"]
        with self.assertRaises(ValueError):
            self.verify()

    def test_duplicate_keys_at_every_level(self):
        raw = json.dumps(self.approval).encode()
        for key in (b'"kind":', b'"max_files":', b'"role":'):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "duplicate"):
                self.verify(raw=raw.replace(key, key + b' null, ' + key, 1))

    def test_closed_schema_and_digest_format(self):
        for changes in (dict(allow_code=True), dict(files=[]), dict(files={}), dict(limits=None)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.verify(raw=json.dumps(self.approval | changes).encode())
        entry = self.approval["files"][0]
        for changes in (dict(extra=1), dict(role=None), dict(sha256="f" * 63),
                        dict(sha256="z" * 64), dict(sha256=None)):
            self.approval["files"][0] = entry | changes
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.verify()

    def test_bounded_strict_manifest_json(self):
        self.approval["license_review"] = 'review/"[[[example]]]"'
        raw = json.dumps(self.approval).encode()
        self.verify(raw=raw.ljust(65536))
        for bad in (
            raw.ljust(65537), b"\xff", raw.decode().encode("utf-16-le"),
            b"[" * 1500 + b"]" * 1500,
            raw.replace(b'"size_bytes": 3', b'"size_bytes": true'),
            raw.replace(b'"size_bytes": 3', b'"size_bytes": 3.0'),
            raw.replace(b'"size_bytes": 3', b'"size_bytes": ' + b'9' * 5000),
            raw.replace(b'"max_files": 2', b'"max_files": NaN'),
        ):
            with self.subTest(prefix=bad[:20]), self.assertRaises(ValueError):
                self.verify(raw=bad)

    def test_duplicate_paths_and_case_collisions(self):
        self.approval["limits"].update(max_files=3, max_total_bytes=8)
        self.approval["files"].append(self.approval["files"][0].copy())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.verify()
        # Even different file names cannot introduce two spellings of a directory.
        alias = self.root / "Weights"
        alias.mkdir(exist_ok=True)
        (alias / "vocab.txt").write_bytes(b"v")
        self.approval["files"][-1] = _entry("Weights/vocab.txt", "tokenizer", b"v")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.verify()

    def test_absolute_traversal_and_noncanonical_paths(self):
        for prefix in ("/", "C:/", "C:\\", "../", "./", "weights/../", "weights//",
                       "weights/./", "weights\\", "w\u00e9/", "we\u0301/", "weights\x00/"):
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, "path"):
                self.approval["files"][0]["path"] = prefix + "model.safetensors"
                self.verify()

    def test_disallowed_names_and_role_mismatch_even_with_matching_bytes(self):
        current = self.weights
        for role, name in (
            ("weights", "model.bin"), ("weights", "model.pkl"), ("weights", "run.py"),
            ("weights", "adapter_model.safetensors"), ("config", "generation_config.json"),
            ("tokenizer", "chat_template.json"), ("config", "model.safetensors"),
        ):
            current = current.rename(current.with_name(name))
            self.approval["files"][0] = _entry("weights/" + name, role, b"abc")
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.verify()

    def test_declared_caps_and_pilot_limits(self):
        limits = self.approval["limits"]
        for field, value in (
            ("max_files", 1), ("max_file_bytes", 2), ("max_total_bytes", 4),
            ("max_files", 65), ("max_file_bytes", (512 << 20) + 1),
            ("max_total_bytes", (512 << 20) + 1), ("max_file_bytes", True),
        ):
            self.approval["limits"] = limits | {field: value}
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.verify()
        self.approval["limits"] = limits | dict(max_file_bytes=32 << 20, max_total_bytes=32 << 20)
        self.approval["files"][1]["size_bytes"] = (16 << 20) + 1
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.verify()

    def test_changed_bytes_and_short_or_long_files(self):
        for content in (b"abd", b"ab", b"abcd"):
            self.weights.write_bytes(content)
            with self.subTest(content=content), self.assertRaises(ValueError):
                self.verify()

    def test_bounded_stream_checks_length_independently_of_stat(self):
        # Keep the three-byte file on disk and vary only the bytes read.
        original_open = Path.open

        class CheckedStream(BytesIO):
            def read(self, size=-1):
                if not 0 < size <= min(2, 4 - self.tell()):
                    raise AssertionError("exceeded chunk or one-byte overflow probe")
                return super().read(size)

        def open_file(path, *args, **kwargs):
            if path == self.weights:
                return CheckedStream(payload)
            return original_open(path, *args, **kwargs)

        with (
            patch.object(artifact_manifest, "_CHUNK_BYTES", 2),
            patch.object(Path, "open", open_file),
        ):
            payload = b"abc"
            self.verify()
            for payload in (b"ab", b"abcd-more"):
                with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "length"):
                    self.verify()

    def test_stops_scanning_at_first_unapproved_entry(self):
        def entries():
            yield SimpleNamespace(name="extra")
            self.fail("read past unexpected entry")

        with patch.object(artifact_manifest.os, "scandir", return_value=nullcontext(entries())):
            with self.assertRaisesRegex(ValueError, "unexpected"):
                self.verify()

    def test_fail_in_path_order(self):
        self.weights.write_bytes(b"bad")
        self.config.write_bytes(b"no")
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "config.json"):
                self.verify()
            self.approval["files"].reverse()

    def test_missing_extra_and_nonregular_inventory(self):
        extra = self.weights.parent / "extra.txt"
        extra.write_bytes(b"")
        with self.assertRaises(ValueError):
            self.verify()
        extra.unlink()
        extra.mkdir()
        with self.assertRaises(ValueError):
            self.verify()
        extra.rmdir()
        self.config.unlink()
        with self.assertRaises(ValueError):
            self.verify()
        self.config.mkdir()
        with self.assertRaises(ValueError):
            self.verify()

    def test_file_links_even_to_matching_bytes(self):
        target = self.config.rename(self.root.parent / "external")
        for link in (self.config.hardlink_to, self.config.symlink_to):
            link(target)
            with self.subTest(link=link.__name__), self.assertRaises(ValueError):
                self.verify()
            self.config.unlink()

    def test_directory_and_root_links(self):
        directory = self.weights.parent
        target = directory.rename(self.root.parent / "external")
        directory.symlink_to(target, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.verify()
        directory.unlink()
        target.rename(directory)
        stage = self.root.rename(self.root.parent / "real")
        self.root.symlink_to(stage, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.verify()
