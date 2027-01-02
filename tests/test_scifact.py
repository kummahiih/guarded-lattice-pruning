"""SciFact preparation and a full-size split check with invented rows only."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from guarded_lattice_pruning import _minilm_desktop as desktop
from guarded_lattice_pruning import _scifact as scifact
from guarded_lattice_pruning._minilm_data import _split, check_splits
from guarded_lattice_pruning.minilm_trial import calibration_draw


HEADER = b"query-id\tcorpus-id\tscore\r\n"


def judgments(first, count, extra):
    rows = [(i, 1) for i in range(first, first + count)]
    rows += [(i, 2) for i in range(first, first + extra)]
    return HEADER + "".join(f"{q}\t{d}\t1\r\n" for q, d in rows).encode()


def snapshot(**roles):
    return SimpleNamespace(files=[SimpleNamespace(path=name, role=role)
                                  for name, role in roles.items()])


class SciFactTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def _stage(self, *, articles=None, claims=None):
        articles, claims = articles or {}, claims or {}
        files = {
            (scifact.DATA, "corpus/corpus-00000-of-00001.parquet"): b"docs",
            (scifact.DATA, "queries/queries-00000-of-00001.parquet"): b"claims",
            (scifact.QRELS, "train.tsv"): judgments(1, 809, 110),
            (scifact.QRELS, "test.tsv"): judgments(810, 300, 39),
        }

        def download(source, name, limit, *, dataset):
            self.assertTrue(dataset)
            raw = files[source, name]
            self.assertLessEqual(len(raw), limit)
            return raw

        def rows(raw):
            if raw == b"docs":
                for i in range(5183, 0, -1):
                    yield dict(_id=str(i), title="Title", text=articles.get(i, f"article {i}"))
            else:
                for i in range(1109, 0, -1):
                    yield dict(_id=str(i), title="ignored", text=claims.get(i, f"claim {i}"))

        pins = dict(corpus=sha256(b"docs").hexdigest(), queries=sha256(b"claims").hexdigest())
        self.enterContext(patch.object(scifact, "_PARQUET", pins))
        with patch.object(scifact, "_parquet", rows):
            digests = scifact.prepare_scifact(self.root, download)
        self.assertEqual(digests, {k: sha256(v).hexdigest() for (_, k), v in files.items()})
        return digests

    def test_pinned_conversion_and_frozen_draw(self):
        self._stage()
        data = snapshot(**{"corpus.jsonl": "corpus", "queries.jsonl": "queries"})
        labels = snapshot(**{"train.tsv": "qrels", "test.tsv": "qrels"})
        splits = check_splits(self.root / "data", data, self.root / "qrels", labels, fixture=False)
        inputs = scifact.read_scifact(self.root, lambda text: [int(text.split()[-1])])
        self.assertEqual(len(calibration_draw(inputs, 256).examples), 512)
        self.assertEqual(inputs.judgments["q:810"], (("d:1", 1), ("d:2", 1)))
        for split, tokens in zip(splits, inputs[:4], strict=True):
            prefix = "title article" if split.name == "corpus" else "claim"
            hashes = {key: sha256(f"{prefix} {i}".encode()).hexdigest()
                      for key, (i,) in tokens.items()}
            self.assertEqual(_split(split.name, tokens, hashes), split)

    def test_desktop_preserves_repeated_candidates_and_unedited_tokenizer_input(self):
        digests = self._stage(articles={1: "artic\u00adle 2", 3: "art\u200bicle 3"},
                              claims={810: "clai\u2060m 810"})
        with redirect_stdout(StringIO()) as output:
            desktop.record(self.root, digests, dataset=True)
            receipt = desktop.verify(self.root, dataset=True)
        self.assertEqual(receipt["text_audit"], dict(
            formatting_rows=3, repeated_articles=1, train_test_matches=0,
            repeated_train_claims=0, repeated_test_claims=0))
        self.assertIn("all 5183 document IDs retained", output.getvalue())
        self.assertNotIn("Title", output.getvalue())
        inputs = scifact.read_scifact(self.root, str.encode)
        self.assertEqual(tuple(map(len, inputs[:4])), (512, 128, 300, 5183))
        self.assertEqual(bytes(inputs.corpus["d:1"]), "Title artic\u00adle 2".encode())
        self.assertEqual(bytes(inputs.corpus["d:2"]), b"Title article 2")
        self.assertEqual(bytes(inputs.queries["q:810"]), "clai\u2060m 810".encode())
        self.assertEqual(inputs.judgments["q:810"], (("d:1", 1), ("d:2", 1)))
        path = self.root / "receipt.json"
        receipt["text_audit"] = {"formatting_rows": 3, "repeated_articles": 1}
        path.write_text(json.dumps(receipt))
        with redirect_stdout(StringIO()):
            self.assertEqual(desktop.verify(self.root, dataset=True)["text_audit"]["train_test_matches"], 0)
        receipt["text_audit"]["repeated_articles"] = 0
        path.write_text(json.dumps(receipt))
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "changed"):
            desktop.verify(self.root, dataset=True)
        receipt["source_sha256"] = {}
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "Parquet SHA-256"):
            desktop.verify(self.root, dataset=True)

    def test_desktop_corpus_controls_only_affect_overlap_keys(self):
        articles = {i: f"arti{mark}cle 5" for i, mark in enumerate("\u0082\u0094\u0096\u200e", 1)}
        digests = self._stage(articles=articles)
        with redirect_stdout(StringIO()):
            desktop.record(self.root, digests, dataset=True)
            receipt = desktop.verify(self.root, dataset=True)
        self.assertEqual(receipt["text_audit"]["formatting_rows"], 4)
        self.assertEqual(receipt["text_audit"]["repeated_articles"], 4)
        inputs = scifact.read_scifact(self.root, str.encode)
        self.assertEqual(len(inputs.corpus), 5183)
        for i, article in articles.items():
            self.assertEqual(bytes(inputs.corpus[f"d:{i}"]), f"Title {article}".encode())
        data = snapshot(**{"corpus.jsonl": "corpus", "queries.jsonl": "queries"})
        labels = snapshot(**{"train.tsv": "qrels", "test.tsv": "qrels"})
        with self.assertRaisesRegex(ValueError, r"U\+0082, U\+0094, U\+0096, U\+200E"):
            check_splits(self.root / "data", data, self.root / "qrels", labels, fixture=False)

    def test_desktop_blocks_claim_overlap_with_articles(self):
        digests = self._stage(claims={810: "Title arti\u00adcle 1"})
        with self.assertRaisesRegex(ValueError, "queries.jsonl: overlapping"):
            desktop.record(self.root, digests, dataset=True)
        self.assertFalse((self.root / "receipt.json").exists())

    def test_desktop_reserves_test_text_and_backfills_before_splitting(self):
        order = sorted(range(1, 810), key=lambda i: sha256(f"2401:q:{i}".encode()).digest())
        # The first train claim matches two test IDs with different judgments.
        # The next duplicate straddles the calibration/validation boundary.
        digests = self._stage(claims={order[0]: "Ｃl\u0082a\u0094i\u0096m\u200e 810",
                                      order[513]: f"Ｃlai\u200dm  {order[512]}",
                                      849: "claim 810"})
        with redirect_stdout(StringIO()) as output:
            desktop.record(self.root, digests, dataset=True)
            receipt = desktop.verify(self.root, dataset=True)
        self.assertEqual(receipt["text_audit"], dict(
            formatting_rows=2, repeated_articles=0, train_test_matches=1,
            repeated_train_claims=1, repeated_test_claims=1))
        self.assertNotIn("claim 810", output.getvalue())
        inputs = scifact.read_scifact(self.root, lambda text: [int(text.split()[-1])])
        self.assertEqual(list(inputs.calibration), [f"q:{i}" for i in order[1:513]])
        self.assertEqual(list(inputs.validation), [f"q:{i}" for i in order[514:642]])
        self.assertEqual(set(inputs.queries), {f"q:{i}" for i in range(810, 1110)})
        self.assertEqual(inputs.queries["q:810"], inputs.queries["q:849"])
        self.assertNotEqual(inputs.judgments["q:810"], inputs.judgments["q:849"])
        self.assertEqual(sum(map(len, inputs.judgments.values())), 339)
        self.assertEqual(len(calibration_draw(inputs, 256).examples), 512)
        for name in ("calibration", "validation", "queries"):
            tokens = getattr(inputs, name)
            hashes = {key: sha256(f"claim {i}".encode()).hexdigest() for key, (i,) in tokens.items()}
            self.assertEqual(_split(name, tokens, hashes).sha256, receipt["splits"][name])

        data = snapshot(**{"corpus.jsonl": "corpus", "queries.jsonl": "queries"})
        labels = snapshot(**{"train.tsv": "qrels", "test.tsv": "qrels"})
        with self.assertRaisesRegex(ValueError, "queries.jsonl: overlapping"):
            check_splits(self.root / "data", data, self.root / "qrels", labels, fixture=False)

    def test_desktop_requires_640_eligible_train_claims_before_tokenization(self):
        digests = self._stage(claims=dict.fromkeys(range(1, 171), "claim 810"))
        with self.assertRaisesRegex(ValueError, "639 distinct train claims"):
            desktop.record(self.root, digests, dataset=True)
        self.assertFalse((self.root / "receipt.json").exists())
        with self.assertRaisesRegex(ValueError, "639 distinct train claims"):
            scifact.read_scifact(self.root, self.fail)

    def test_desktop_rejects_empty_keys_and_unsupported_controls_without_logging_rows(self):
        for claims, reason in (({810: "\u200b"}, "empty normalized"),
                               ({810: "secret\u0095\u200f"}, r"U\+0095, U\+200F"),
                               ({810: "secret\x00", 811: "secret\u202e"}, r"U\+0000, U\+202E")):
            with self.subTest(reason=reason), TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                digests = self._stage(claims=claims)
                with self.assertRaisesRegex(ValueError, reason) as error:
                    desktop.record(self.root, digests, dataset=True)
                self.assertNotIn("secret", str(error.exception))

    def test_mismatch_before_parquet_import(self):
        with patch.object(scifact, "_parquet", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                scifact.prepare_scifact(self.root, lambda *args, **kwargs: b"bad")

    def test_reject_malformed_rows_and_judgments(self):
        for row in (dict(_id="1\n2", title="A", text="B"), dict(_id="1", title=None, text="B"),
                    dict(_id=1, title="A", text="B"), dict(_id="1", title="A", text=" ")):
            with self.assertRaises(ValueError):
                scifact._record("corpus", row)
        for raw in (b"1\t2\t1", HEADER + b"1\t2\t0", HEADER + b"1\t2\t1\t3"):
            with self.assertRaises(ValueError):
                tuple(scifact._qrels(raw))
