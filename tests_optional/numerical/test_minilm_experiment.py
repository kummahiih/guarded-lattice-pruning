"""Rehearse the two commands' reporting paths without a model framework."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from guarded_lattice_pruning import _minilm_experiment as experiment
from guarded_lattice_pruning._minilm_timing import TimingRun
from guarded_lattice_pruning.minilm_preflight import trial_plan
from guarded_lattice_pruning.minilm_trial import Case, Inputs, cases


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "result.json"
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.data = Inputs({"c": (1,)}, {"v": (2,)}, {f"q{i}": (3,) for i in range(300)},
                           {"a": (4,), "b": (5,)}, {f"q{i}": (("a", 1),) for i in range(300)})
        self.plan = trial_plan()
        self.original = Case("original", 1536)
        self.trace = TimingRun(0.1, (0.01,) * 100, 1 << 29)
        self.counts = {1536: 22713216} | dict(zip(
            (w.retained_width for w in self.plan.budgets.rows),
            self.plan.reduced_parameters, strict=True))
        self.held = []
        self.rounds = []
        self.report = {"complete": False}

    def export(self, model, child, validation, *, timed=False, extra=()):
        count = self.counts[model.width]
        sizes = {"config.json": 216, "model.safetensors": 4 * count}
        self.rounds.append(model)
        if extra:
            self.held.append(model)
            self.assertEqual(extra, ((3,),) * 300 + ((4,), (5,)))
        vectors = np.array([[1., 0.]] * 301 + [[0., 1.]])
        return count, sizes, 0.1, self.trace, vectors

    def test_scifact_report_keeps_aggregate_text_counts(self):
        counts = {"formatting_rows": 7, "repeated_articles": 1}
        loader = Mock()
        loader.load_teacher.return_value = (self.original, object())
        with (patch.dict("sys.modules", {"torch": Mock(), "guarded_lattice_pruning._minilm_local": loader}),
              patch.object(experiment, "version", return_value="fixture"),
              patch.object(experiment, "read_scifact", return_value=self.data),
              patch.object(experiment, "_full")):
            experiment.run(self.path.parent, self.path, True, None, text_audit=counts)
        report = json.loads(self.path.read_bytes())
        self.assertEqual(report["text_audit"], counts)
        self.assertTrue(report["development_only"])

    def test_scifact_curve_uses_one_retrieval_pass_and_five_rounds(self):
        fits = {case: () for case in cases(self.plan)}
        costs = dict.fromkeys((*self.plan.arms, "moments"), 1.0)
        with (patch.object(experiment, "_fit_layers", return_value=(fits, costs)),
              patch.object(experiment, "_export", self.export),
              patch.object(experiment, "assemble_bert", lambda teacher, fit, w: Case("other", w))):
            experiment._full(self.original, self.data, None, self.report, self.path)
        self.assertEqual((len(self.held), len(self.rounds)), (50, 250))
        self.assertEqual(self.output.getvalue().count("Scoring 300 queries against 2 articles"), 50)
        self.assertEqual(len(self.report["results"]), 50)
        self.assertEqual(self.report["windows_two_pass_vs"]["static"]["ndcg_delta"], 0.)
        experiment._write(self.path, self.report)
        row = json.loads(self.path.read_bytes())["results"]["windows_two_pass/768"]
        self.assertEqual(row["ndcg_at_10"], 1.)
        self.assertEqual(row["timing"]["throughput"], 100.)
        self.assertEqual(row["timing"]["paired_deltas"], [0.] * 5)

    def test_reload_timeout_identifies_the_phase_without_echoing_input(self):
        def save(model, root):
            root.mkdir()
            return ()

        loader = Mock()
        loader.encode.return_value = np.ones(2)
        with (patch.dict("sys.modules", {"guarded_lattice_pruning._minilm_local": loader}),
              patch.object(experiment, "save_bert", save),
              patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("child", 900)) as run,
              self.assertRaisesRegex(TimeoutError, "Stock reload and encoding exceeded 900 s")):
            experiment._export(self.original, "child", ((99123,),), timed=True, extra=((99124,),))
        self.assertEqual(run.call_args.kwargs["timeout"], self.plan.measurement.timeout_seconds)
        self.assertNotIn("stderr", run.call_args.kwargs)
        output = self.output.getvalue()
        self.assertIn("Computing 1 reference", output)
        self.assertIn("Reloading and timing on CPU", output)
        self.assertNotIn("9912", output)

    def test_failed_first_export_leaves_incomplete_report(self):
        with (patch.object(experiment, "_fit_layers", return_value=(dict.fromkeys(cases(self.plan), ()), {})),
              patch.object(experiment, "assemble_bert"),
              patch.object(experiment, "_export", side_effect=ValueError("rejected export")),
              self.assertRaisesRegex(ValueError, "rejected export")):
            experiment._full(self.original, self.data, None, self.report, self.path)
        saved = json.loads(self.path.read_bytes())
        self.assertFalse(saved["complete"])
        self.assertFalse(saved["results"])

    def test_smoke_checks_two_sizes_and_never_uses_retrieval(self):
        with (patch.object(experiment, "_export", self.export),
              patch.object(experiment, "prepare_bert", lambda t, p, c, a, b: (c, ()))):
            experiment._smoke(self.original, lambda text: (1,), None, self.report)
        self.assertEqual(self.rounds, [self.original, Case("static", 768)])
        self.assertFalse(self.held)
        self.assertEqual([x["parameters"] for x in self.report["exports"]], [22713216, 19169664])
