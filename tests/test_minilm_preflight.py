"""GLP-24 uses synthetic, independently pinned local files and no model imports."""

from datetime import date
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from _minilm_fixture import model_files, pack, stage
from guarded_lattice_pruning.minilm_preflight import preflight, trial_plan


RECORD = Path(__file__).resolve().parents[1] / "doc/results/glp-22/profile.json"
WEIGHTS = "model.safetensors"


def rows(*pairs):
    return b"".join(json.dumps(dict(id=k, text=v)).encode() + b"\n" for k, v in pairs)


class MiniLMTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.model = model_files()
        self.data = {
            "corpus.jsonl": rows(("d1", "article one"), ("d2", "article two")),
            "queries.jsonl": rows(("a", "train A"), ("b", "train B"), ("c", "test C")),
        }
        self.qrels = {"train.tsv": b"a\td1\t1\nb\td2\t1\n", "test.tsv": b"c\td2\t1\n"}
        self.options = dict(
            rights={name: "fixture-review" for name in
                    ("fixture/minilm", "fixture/scifact", "fixture/scifact-qrels")},
            profile=json.loads(RECORD.read_bytes()), observed={}, as_of=date(2027, 1, 2),
            fixture=True,
        )
        raw = self.model[WEIGHTS]
        end = 8 + int.from_bytes(raw[:8], "little")
        self.header, self.payload = json.loads(raw[8:end]), raw[end:]

    def inputs(self):
        return (stage(self.base, "fixture/minilm", self.model),
                stage(self.base, "fixture/scifact", self.data),
                stage(self.base, "fixture/scifact-qrels", self.qrels))

    def check(self, **changes):
        return preflight(*self.inputs(), **(self.options | changes))

    def test_pinned_miniature_is_read_only_and_cannot_clear_review(self):
        stages = self.inputs()
        before = {p: p.read_bytes() for p in self.base.rglob("*") if p.is_file()}
        with patch("socket.socket", side_effect=AssertionError("network access")):
            result = preflight(*stages, **self.options)
        self.assertEqual(before, {p: p.read_bytes() for p in self.base.rglob("*") if p.is_file()})
        self.assertEqual(result.manifest_pins, tuple(s.trusted_sha256 for s in stages))
        self.assertIn("synthetic fixture only", result.holds)
        self.assertIn("missing or held review decision", result.holds)
        self.assertEqual([r.retained_width for r in result.plan.budgets.rows], [24, 16, 8])
        self.assertEqual([(s.name, s.count) for s in result.splits],
                         [("calibration", 1), ("validation", 1), ("queries", 1), ("corpus", 2)])
        self.assertNotIn(str(self.base), repr(result))
        self.assertNotIn("article one", repr(result))
        with self.assertRaisesRegex(ValueError, "framework review"):
            self.check(fixture=False)

    def test_each_manifest_needs_a_separate_trusted_pin(self):
        inputs = list(self.inputs())
        for i in range(3):
            with self.subTest(index=i), self.assertRaisesRegex(ValueError, "trusted"):
                other = inputs.copy()
                other[i] = inputs[i]._replace(trusted_sha256="b" * 64)
                preflight(*other, **self.options)
        (inputs[2].root / "test.tsv").write_bytes(b"c\td1\t1\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            preflight(*inputs, **self.options)

    def test_reject_different_revision_even_with_new_pin(self):
        model, data, qrels = self.inputs()
        record = json.loads(data.manifest.read_bytes())
        raw = json.dumps(record | dict(revision="f" * 40)).encode()
        data.manifest.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "immutable revision"):
            preflight(model, data._replace(trusted_sha256=sha256(raw).hexdigest()),
                      qrels, **self.options)

    def test_missing_or_unmatched_rights(self):
        for source in self.options["rights"]:
            rights = self.options["rights"].copy()
            del rights[source]
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "rights"):
                self.check(rights=rights)
        for ref in ("", "unapproved"):
            inputs = list(self.inputs())
            inputs[2] = stage(self.base, "fixture/scifact-qrels", self.qrels, license_review=ref)
            with self.subTest(ref=ref), self.assertRaisesRegex(ValueError, "license"):
                preflight(*inputs, **self.options)

    def test_reject_configuration_drift_and_custom_code(self):
        config = json.loads(self.model["config.json"])
        for change in (dict(num_attention_heads=1), dict(intermediate_size=31),
                       dict(hidden_size=True), dict(auto_map={"AutoModel": "mod.Class"}),
                       dict(architectures=["Other"]), dict(trust_remote_code=True)):
            self.model["config.json"] = json.dumps(config | change).encode()
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check()
        self.model["config.json"] = json.dumps(config).encode()
        self.model["tokenizer_config.json"] = b'{"auto_map":{"AutoTokenizer":"mod.Class"}}'
        with self.assertRaisesRegex(ValueError, "file roles"):
            self.check()

    def test_special_ids_and_wordpiece_entries(self):
        vocab = self.model["vocab.txt"]
        for token, other in ((b"[CLS]", b"[OTHER]"), (b"cat", b"a b"),
                             (b"cat", b"cat\x00"), (b"cat", b"x" * 257)):
            self.model["vocab.txt"] = vocab.replace(token, other)
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "WordPiece"):
                self.check()

    def test_tensor_keys_metadata_dtypes_and_exact_shapes(self):
        key = "encoder.layer.1.intermediate.dense.weight"
        bad = self.header.copy()
        del bad[key]
        for header in (bad, self.header | {"adapter.weight": self.header[key]},
                       self.header | {"__metadata__": {"format": "pickle"}}):
            self.model[WEIGHTS] = pack(header, self.payload)
            with self.assertRaises(ValueError):
                self.check()
        for change in (dict(dtype="F16"), dict(shape=[8, 32]), dict(shape=[10**15, 8]),
                       dict(extra=1), dict(shape=[32.0, 8])):
            self.model[WEIGHTS] = pack(self.header | {key: self.header[key] | change}, self.payload)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.check()

    def test_offsets_must_cover_the_payload_exactly_once(self):
        key = "embeddings.position_ids"
        for offsets in ([0, len(self.payload) + 1], [1, 2049], [0, 2047], [-1, 2047],
                        [False, 2048], [2048, 0], [0, 2048, 0]):
            header = self.header | {key: dict(self.header[key], data_offsets=offsets)}
            self.model[WEIGHTS] = pack(header, self.payload)
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                self.check()
        self.model[WEIGHTS] = pack(self.header, self.payload + bytes(8))
        with self.assertRaisesRegex(ValueError, "unclaimed"):
            self.check()

    def test_reject_wrong_legacy_position_buffer(self):
        self.model[WEIGHTS] = pack(self.header, b"\x01" + self.payload[1:])
        with self.assertRaisesRegex(ValueError, "position IDs"):
            self.check()

    def test_reject_malformed_or_oversized_headers(self):
        for raw in (b'{"x":0,"x":1}', b'{"value":NaN}', b"{" * 2000 + b"}" * 2000,
                    b"{" + bytes(65536) + b"}"):
            raw += b" " * (-len(raw) % 8)
            self.model[WEIGHTS] = len(raw).to_bytes(8, "little") + raw + self.payload
            with self.subTest(size=len(raw)), self.assertRaisesRegex(ValueError, "header"):
                self.check()

    def test_split_identities_are_stable_and_content_bound(self):
        first = self.check().splits
        self.data["queries.jsonl"] = rows(("b", "train B"), ("c", "test C"), ("a", "train A"))
        self.assertEqual(first, self.check().splits)
        self.data["corpus.jsonl"] = rows(("d1", "revised article"), ("d2", "article two"))
        last = self.check().splits
        self.assertEqual(first[:3], last[:3])
        self.assertNotEqual(first[-1].sha256, last[-1].sha256)

    def test_split_leakage_by_id_and_normalized_text(self):
        self.qrels["test.tsv"] += b"a\td2\t1\n"
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.check()
        self.qrels["test.tsv"] = b"c\td2\t1\n"
        for key, text in (("a", "unrelated"), ("d3", "  ＴrAIN    A "), ("d4", "TEST c")):
            self.data["corpus.jsonl"] = rows((key, text), ("d1", "first"), ("d2", "second"))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "overlapping"):
                self.check()

    def test_formal_preflight_still_rejects_formatting_and_repeated_articles(self):
        for text, reason in (("art\u00adicle", r"U\+00AD"), ("Ａrticle", "overlapping")):
            self.data["corpus.jsonl"] = rows(("d1", "article"), ("d2", text))
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, reason):
                self.check()

    def test_retrieval_schema_and_references(self):
        for value in (b"", b"c\td9\t1\n", b"c\td1\t0", b"c\td1\t1\n" * 2):
            self.qrels["test.tsv"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.check()
        self.qrels["test.tsv"] = b"c\td1\t1"
        for row in (b'{"id":"d3","id":"d4","text":"x"}', b'{"id":"d3","text":0}',
                    rows(("d3", "x" * 65536)), rows(("d1", "duplicate ID"))):
            self.data["corpus.jsonl"] = rows(("d1", "one"), ("d2", "two")) + row
            with self.subTest(size=len(row)), self.assertRaises(ValueError):
                self.check()

    def test_budget_and_resource_checks_precede_file_access(self):
        needed = trial_plan().estimated_bytes
        self.assertEqual(trial_plan(memory_cap=needed).estimated_bytes, needed)
        with self.assertRaises(MemoryError):
            trial_plan(memory_cap=needed - 1)
        with patch("pathlib.Path.open", side_effect=AssertionError("file access")):
            with self.assertRaises(MemoryError):
                preflight(None, None, None, memory_cap=1, **self.options)

    def test_full_size_schedule_and_comparison_settings(self):
        plan = trial_plan()
        widths = (1384, 1232, 1072, 920, 768, 616, 384)
        requests = (10, 20, 30, 40, 50, 60, 75)
        self.assertEqual(plan.budgets.assignments,
                         tuple((Fraction(p, 100), w) for p, w in zip(requests, widths, strict=True)))
        self.assertEqual(plan.original_parameters, 22713216)
        self.assertEqual(plan.reduced_parameters, tuple(22713216 - 6 * 769 * (1536 - w)
                                                        for w in widths))
        self.assertEqual(plan.arms, ("static", "windows", "windows_segment", "windows_two_pass",
                                     "reversal", "reversal_segment", "reversal_two_pass"))
        self.assertEqual(plan.measurement, ("cpu", "float32", 1, 1, 256, "masked_mean", "l2",
                                            True, 20, 100, 5, 2402, 900))
        self.assertEqual([r for r in plan.budgets.deleted_groups(1) if r % plan.window_size == 0],
                         [616])
        self.assertEqual(plan.damping, 1e-4)
        self.assertLess(plan.workspace_bytes, 1 << 30)
        self.assertLess(plan.estimated_bytes, 6 << 30)
