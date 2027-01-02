"""SciFact preparation and a full-size split check with invented rows only."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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

    def test_pinned_conversion_and_frozen_draw(self):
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
                    yield dict(_id=str(i), title="Title", text=f"article {i}")
            else:
                for i in range(1109, 0, -1):
                    yield dict(_id=str(i), title="ignored", text=f"claim {i}")

        pins = dict(corpus=sha256(b"docs").hexdigest(), queries=sha256(b"claims").hexdigest())
        with patch.object(scifact, "_PARQUET", pins), patch.object(scifact, "_parquet", rows):
            digests = scifact.prepare_scifact(self.root, download)
        self.assertEqual(digests, {k: sha256(v).hexdigest() for (_, k), v in files.items()})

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
