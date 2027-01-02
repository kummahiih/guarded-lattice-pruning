"""Run the standalone stock timing process on generated GLP-23 exports only."""

from base64 import b64decode
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import test_bert_adapter as bert
import test_minilm_trial as trial


def setUpModule():
    trial.setUpModule()


class ReloadTests(unittest.TestCase):
    def setUp(self):
        self.model = bert._fixture()
        self.root = Path(self.enterContext(TemporaryDirectory())) / "export"
        self.ids = [14, 15, 16, 17]

    def launch(self, pins, timed, sequences=None):
        home = self.enterContext(TemporaryDirectory())
        child = Path(__file__).resolve().parents[2] / "tools/_minilm_reload.py"
        request = dict(pins=pins, example=self.ids, length=6, time=timed)
        if sequences is not None:
            request["sequences"] = sequences
        return subprocess.run(
            [sys.executable, "-I", "-B", str(child), str(self.root.resolve())],
            input=json.dumps(request), text=True, capture_output=True, timeout=90,
            env=bert._environment(home), cwd=home,
        )

    def test_timing_and_validation_match_in_memory_encoder(self):
        import numpy as np
        from guarded_lattice_pruning._minilm_retrieval import embedding

        for timed in (False, True):
            with self.subTest(timed=timed):
                model = self.model
                if timed:
                    model = bert.narrow_bert(self.model, bert.KEEP, **bert._batch(bert.CALIBRATION),
                                             damping=bert.DAMPING)
                self.root = self.root.with_name(f"export-{timed}")
                pins = {f.path: f.sha256 for f in bert.save_bert(model, self.root)}
                sequences = [[22, 23], self.ids] if timed else None
                launch = self.launch(pins, timed, sequences)
                self.assertEqual(launch.returncode, 0, launch.stderr)
                result = json.loads(launch.stdout)
                rows = [self.ids + [0, 0]]
                target = embedding(bert._outputs(model, rows)[0].numpy(), np.array(rows) != 0)
                np.testing.assert_allclose(result["embedding"], target, atol=1e-5, rtol=1e-5)
                if timed:
                    self.assertIn("Encoded 2/2 sequences", launch.stderr)
                    raw = b64decode(result["vectors_b64"], validate=True)
                    vectors = np.frombuffer(raw, dtype="<f4").reshape(2, 8)
                    rows = [[22, 23, 0, 0, 0, 0]]
                    first = embedding(bert._outputs(model, rows)[0].numpy(), np.array(rows) != 0)
                    np.testing.assert_allclose(vectors, (first, target), atol=1e-5, rtol=1e-5)
                else:
                    self.assertNotIn("Encoded", launch.stderr)
                    self.assertNotIn("vectors_b64", result)
                self.assertEqual(result["parameters"], bert._parameters(model))
                self.assertEqual(len(result["latencies"]), 100 if timed else 0)
                self.assertTrue(all(t > 0 for t in result["latencies"]))
                self.assertGreater(result["cold_seconds"], 0)
                self.assertGreater(result["peak_rss_bytes"], 0)

    def test_mismatched_pin_fails_before_load(self):
        pins = {f.path: f.sha256 for f in bert.save_bert(self.model, self.root)}
        pins["model.safetensors"] = "0" * 64
        launch = self.launch(pins, False)
        self.assertNotEqual(launch.returncode, 0)
        self.assertIn("export digest mismatch", launch.stderr)
        self.assertEqual(launch.stdout, "")

    def test_bad_sequences_fail_without_echoing_rows(self):
        pins = {f.path: f.sha256 for f in bert.save_bert(self.model, self.root)}
        for rows in ([[999123]], [[0]], [[]], [[1]] * 6001):
            launch = self.launch(pins, False, rows)
            self.assertNotEqual(launch.returncode, 0)
            self.assertNotIn("999123", launch.stderr)
            self.assertEqual(launch.stdout, "")
