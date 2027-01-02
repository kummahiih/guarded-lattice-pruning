"""Offline BERT review receipts and synthetic staging files. No framework imports."""

from copy import deepcopy
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from guarded_lattice_pruning.framework_profile import check_local_bert, check_profile


DAY = date(2027, 1, 2)
RECORD = Path(__file__).resolve().parents[1] / "doc/results/glp-22/profile.json"


def _fixture():
    # Use the proposed filenames and graph, but invent every receipt and digest.
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    rows = record["artifacts"]
    for name in ("scanner", "verifier", "cpu-math", "openmp", "openblas",
                 "libgfortran", "libquadmath"):
        rows[name] = dict(filename=name, native=True)
    observed = {}
    for name, row in rows.items():
        filename = row["filename"]
        digest = sha256(("fixture " + name).encode()).hexdigest()
        observed[name] = dict(
            filename=filename, version=row.get("version", "1.0"), native=row["native"],
            sha256=digest, requires=row.get("requires", []),
        )
        rows[name] = dict(
            **deepcopy(observed[name]), revision="a" * 40, license="fixture",
            origins=[f"https://fixtures.invalid/{filename}"], expected_signer="test",
            provenance=dict(verified=True, signer="test", sha256=digest, subject=filename),
            static_reviewed=True, findings=[],
        )
    rows["torch"]["build"] = "cpu"
    rows["python"]["abi"] = "cp312"
    record.update(
        decision="reviewed", holds=[], valid_until="2027-01-15",
        artifact_count=len(rows), checked_count=len(rows), finding_count=0, issue_count=0,
        advisories={
            f"https://{name}.invalid": dict(
                date=DAY.isoformat(), verified=True, sha256=sha256(name.encode()).hexdigest(),
            ) for name in ("vendor", "distro")
        },
    )
    return record, observed


class FrameworkReviewTests(unittest.TestCase):
    def setUp(self):
        self.profile, self.observed = _fixture()
        self.rows = self.profile["artifacts"]

    def holds(self):
        return check_profile(self.profile, self.observed, as_of=DAY).holds

    def test_complete_invented_receipts_leave_inputs_intact(self):
        before = deepcopy((self.profile, self.observed))
        self.assertEqual(self.holds(), ())
        self.assertEqual(before, (self.profile, self.observed))

    def test_missing_direct_transitive_native_or_scanner_rows(self):
        for name in ("torch", "transformers", "tokenizers", "safetensors", "kernels",
                     "hf-xet", "h11", "pydantic-core", "openmp", "cpu-math", "scanner"):
            with self.subTest(name=name):
                row = self.rows.pop(name)
                actual = self.observed.pop(name)
                self.profile["artifact_count"] = self.profile["checked_count"] = len(self.rows)
                self.assertIn(name, " ".join(self.holds()))
                self.rows[name], self.observed[name] = row, actual

    def test_removing_network_edge_from_both_lists_still_fails(self):
        for items in (self.rows, self.observed):
            items["huggingface-hub"]["requires"].remove("httpx2")
        self.assertIn("huggingface-hub: missing required edge to httpx2", self.holds())

    def test_undeclared_native_library_and_missing_observation(self):
        self.observed["libextra.so"] = self.observed.pop("cpu-math")
        self.assertIn("undeclared artifact libextra.so", self.holds())
        self.assertIn("cpu-math: missing independent inventory entry", self.holds())

    def test_changed_observation_even_at_same_count(self):
        original = self.observed["kernels"]
        for change in (dict(version="0.19.4"), dict(sha256="b" * 64), dict(native=1),
                       dict(requires=[]), dict(filename="replacement.whl")):
            with self.subTest(change=change):
                self.observed["kernels"] = original | change
                self.assertIn("kernels: unreviewed inventory change", self.holds())

    def test_cpu_abi_native_and_wheel_identity(self):
        self.rows["torch"]["build"] = "cuda"
        self.rows["tokenizers"]["native"] = False
        self.rows["safetensors"]["filename"] = "safetensors-0.8.0-py3-none-any.whl"
        self.profile["abi"] = "cp313"
        holds = self.holds()
        self.assertIn("expected a CPU-only torch build", holds)
        self.assertIn("tokenizers: missing or incorrect native classification", holds)
        self.assertIn("safetensors: wrong wheel identity or platform", holds)
        self.assertIn("expected CPython 3.12 on Linux x86-64", holds)

    def test_declared_accelerator_is_outside_cpu_scope(self):
        self.rows["nvidia_cublas"] = self.rows.pop("cpu-math")
        self.observed["nvidia_cublas"] = self.observed.pop("cpu-math")
        self.assertIn("nvidia_cublas: outside CPU profile", self.holds())

    def test_no_provenance_or_feed_bypass(self):
        self.rows["hf-xet"]["provenance"]["verified"] = False
        self.profile["advisories"] = {}
        self.assertIn("hf-xet: unverified digest or provenance mismatch", self.holds())
        self.assertIn("missing advisory sources", self.holds())

    def test_expired_exceptions_reopen(self):
        row = self.rows["tokenizers"]
        finding = dict(
            id="FIXTURE-1", sha256=row["sha256"], severity="low", disposition="exception",
            malicious=False, known_exploited=False, owner="reviewer", evidence="test",
            controls="offline", issued="2027-01-01", expires="2027-01-03",
        )
        row["findings"].append(finding)
        self.profile.update(finding_count=1, issue_count=1)
        self.assertEqual(self.holds(), ())
        finding["expires"] = DAY.isoformat()
        self.assertIn("tokenizers: unresolved finding or invalid exception", self.holds())

    def test_worker_review_is_held_without_approved_wheels(self):
        record = json.loads(RECORD.read_text(encoding="utf-8"))
        review = check_profile(record, {}, as_of=DAY)
        self.assertEqual(record["decision"], "hold")
        self.assertEqual((len(record["artifacts"]), record["checked_count"]), (47, 0))
        self.assertEqual(len(review.issues), 9)
        self.assertIn("missing scanner", review.holds)
        self.assertIn("torch: unverified digest or provenance mismatch", review.holds)
        self.assertIn("checked_count mismatch", review.holds)
        for key in ("artifact_count", "finding_count", "issue_count"):
            self.assertNotIn(f"{key} mismatch", review.holds)
        self.assertFalse(any("wrong wheel" in h or "required edge" in h for h in review.holds))


class LocalBertTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "stage"
        self.root.mkdir()
        self.manifest = Path(temp.name) / "manifest.json"
        self.request = dict(
            device="cpu", model_class="BertModel", config_class="BertConfig",
            tokenizer_class="BertTokenizer", attn_implementation="eager",
            local_files_only=True, use_safetensors=True, trust_remote_code=False,
            allow_pickle=False, use_kernels=False, network=False, credentials=False,
            fresh_cache=True, read_only=True, environment={
                "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_XET": "1",
                "HF_HUB_DISABLE_UPDATE_CHECK": "1", "USE_HUB_KERNELS": "0",
            },
        )
        self.config = dict(
            architectures=["BertModel"], model_type="bert", hidden_size=4,
            vocab_size=5, num_hidden_layers=2, num_attention_heads=2,
            intermediate_size=8, max_position_embeddings=32, type_vocab_size=2,
        )
        # Opaque test data with Safetensors framing, never an executable model.
        header = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        self.assets = {
            "config.json": ("config", json.dumps(self.config).encode()),
            "model.safetensors": ("weights", len(header).to_bytes(8, "little") + header + bytes(4)),
            "vocab.txt": ("tokenizer", b"[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n"),
        }

    def stage(self):
        rows = []
        for name, (role, data) in self.assets.items():
            (self.root / name).write_bytes(data)
            rows.append(dict(
                path=name, role=role, size_bytes=len(data), sha256=sha256(data).hexdigest(),
            ))
        manifest = dict(
            kind="model", source="fixture/tiny", revision="1234abcd" * 5,
            license="fixture", license_review="test", files=rows,
            limits=dict(max_files=6, max_file_bytes=128 << 10, max_total_bytes=256 << 10),
        )
        raw = json.dumps(manifest).encode()
        self.manifest.write_bytes(raw)
        return sha256(raw).hexdigest()

    def check(self, pin, **changes):
        with patch("socket.socket", side_effect=AssertionError("network access")):
            return check_local_bert(
                self.request | changes, self.root, self.manifest, trusted_sha256=pin,
            )

    def test_pinned_stock_model_with_and_without_tokenizer(self):
        result = self.check(self.stage())
        self.assertEqual({f.role for f in result.files}, {"config", "weights", "tokenizer"})
        del self.assets["vocab.txt"]
        (self.root / "vocab.txt").unlink()
        pin = self.stage()
        self.assertEqual(len(self.check(pin, tokenizer_class=None).files), 2)
        with self.assertRaisesRegex(ValueError, "file roles"):
            self.check(pin)

    def test_no_remote_or_custom_loader_options_even_before_file_access(self):
        for change in (
            dict(model_class="AutoModel"), dict(config_class="CustomConfig"),
            dict(tokenizer_class="Plugin"), dict(trust_remote_code=True),
            dict(use_kernels=True), dict(attn_implementation="custom"),
            dict(allow_pickle=True), dict(use_safetensors=False), dict(device="cuda"),
            dict(local_files_only=False), dict(local_files_only=1), dict(network=True),
            dict(fresh_cache=False), dict(read_only=False), dict(credentials=True),
            dict(token="fixture"), dict(repo_id="remote/name"), dict(force_download=True),
        ):
            with (
                self.subTest(change=change), self.assertRaisesRegex(ValueError, "policy"),
                patch("guarded_lattice_pruning.framework_profile.verify_artifact_manifest",
                      side_effect=AssertionError("unexpected file access")),
            ):
                self.check("a" * 64, **change)

    def test_missing_or_changed_offline_controls_and_credentials(self):
        env = self.request["environment"]
        for key in env:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "policy"):
                self.check("a" * 64, environment={k: v for k, v in env.items() if k != key})
        for change in (dict(HF_TOKEN="fixture"), dict(HF_HUB_OFFLINE="0"), dict(USE_HUB_KERNELS="1")):
            with self.assertRaisesRegex(ValueError, "policy"):
                self.check("a" * 64, environment=env | change)

    def test_pinned_config_cannot_enable_code_or_extra_paths(self):
        for changes in (
            dict(model_type="custom"), dict(architectures=["OtherModel"]),
            dict(auto_map={"AutoModel": "other.Class"}), dict(trust_remote_code=True),
            dict(chat_template="template"), dict(custom_generate="file"),
            dict(hidden_size={"auto_map": {}}), dict(_name_or_path="remote/model"),
        ):
            self.assets["config.json"] = "config", json.dumps(self.config | changes).encode()
            with self.subTest(change=changes), self.assertRaisesRegex(ValueError, "stock"):
                self.check(self.stage())

    def test_missing_or_changed_assets_cannot_trigger_retrieval(self):
        for name in self.assets:
            pin = self.stage()
            (self.root / name).unlink()
            with self.subTest(missing=name), self.assertRaises(ValueError):
                self.check(pin)
            pin = self.stage()
            (self.root / name).write_bytes(b"edited")
            with self.subTest(changed=name), self.assertRaises(ValueError):
                self.check(pin)
        with self.assertRaisesRegex(ValueError, "trusted"):
            self.check("0" * 64)

    def test_bounded_config_and_vocabulary(self):
        self.assets["config.json"] = "config", b" " * 65536 + json.dumps(self.config).encode()
        with self.assertRaisesRegex(ValueError, "oversized stock"):
            self.check(self.stage())
        self.assets["config.json"] = "config", json.dumps(self.config | dict(vocab_size=65537)).encode()
        with self.assertRaisesRegex(ValueError, "oversized WordPiece"):
            self.check(self.stage())

    def test_no_fallback_to_pickle_or_shards(self):
        for content in (b"\x80\x04N.", b"PK\x03\x04" + bytes(24), (9 << 20).to_bytes(8, "little") + b"{}"):
            self.assets["model.safetensors"] = "weights", content
            with self.assertRaisesRegex(ValueError, "framing"):
                self.check(self.stage())
        del self.assets["model.safetensors"]
        (self.root / "model.safetensors").unlink()
        for name in ("pytorch_model.bin", "model-00001-of-00001.safetensors"):
            self.assets[name] = "weights", b"unapproved"
            with self.assertRaises(ValueError):
                self.check(self.stage())
            del self.assets[name]
            (self.root / name).unlink()

    def test_reject_extra_pinned_metadata_and_bad_vocab(self):
        self.assets["tokenizer_config.json"] = "tokenizer", b'{"auto_map":{}}'
        with self.assertRaisesRegex(ValueError, "file roles"):
            self.check(self.stage())
        del self.assets["tokenizer_config.json"]
        (self.root / "tokenizer_config.json").unlink()
        for content in (b"a\nb\nc\nd\n", b"a\nb\nc\nd\nd\n"):
            self.assets["vocab.txt"] = "tokenizer", content
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                self.check(self.stage())
