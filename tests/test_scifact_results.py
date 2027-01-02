"""Check the published GLP-25 desktop aggregates without reading any model inputs."""

import csv
from math import isfinite
from pathlib import Path
from statistics import mean
import unittest

from guarded_lattice_pruning.minilm_preflight import trial_plan
from guarded_lattice_pruning.minilm_trial import Case, cases


ROOT = Path(__file__).resolve().parents[1] / "doc/results/glp-25"
LOSSES = ("calibration_loss", "validation_loss", "optimized_loss")


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class DesktopResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = trial_plan()
        cls.rows = read("scifact.csv")
        cls.conditions = {Case(row["arm"], int(row["width"])): row for row in cls.rows}
        cls.original = cls.conditions[Case("original", 1536)]

    def test_planned_widths_stock_exports_and_paired_timings(self):
        expected = cases(self.plan)
        self.assertCountEqual([Case(row["arm"], int(row["width"])) for row in self.rows], expected)
        parameters = dict(zip((b.retained_width for b in self.plan.budgets.rows),
                              self.plan.reduced_parameters, strict=True))
        parameters[1536] = self.plan.original_parameters
        original_bytes = int(self.original["weights_bytes"]) + int(self.original["config_bytes"])
        for case, row in self.conditions.items():
            with self.subTest(case=case):
                self.assertEqual(row["stock_reloaded"], "True")
                self.assertEqual(int(row["parameters"]), parameters[case.width])
                self.assertGreater(int(row["weights_bytes"]), 4 * parameters[case.width])
                for field in ("cold_seconds", "p50_seconds", "p95_seconds", "throughput",
                              "peak_rss_bytes", "preparation_peak_bytes", "preparation_seconds", "macs"):
                    self.assertTrue(0 < float(row[field]) < float("inf"), field)
                self.assertLessEqual(float(row["p50_seconds"]), float(row["p95_seconds"]))
                for i in range(1, self.plan.measurement.processes + 1):
                    delta = float(row[f"paired_delta_{i}_seconds"])
                    self.assertTrue(isfinite(delta))
                    if case.arm == "original":
                        self.assertEqual(delta, 0)
                    else:
                        self.assertLess(delta, 0)
                if case.arm != "original":
                    self.assertLess(int(row["weights_bytes"]) + int(row["config_bytes"]), original_bytes)
                    saving = float(self.original["p50_seconds"]) - float(row["p50_seconds"])
                    self.assertAlmostEqual(float(row["break_even_examples"]) * saving,
                                           float(row["preparation_seconds"]))

    def test_all_six_layer_fits_and_selection_totals(self):
        layers = read("scifact-layers.csv")
        actual = [(Case(row["arm"], int(row["width"])), int(row["layer"])) for row in layers]
        expected = [(case, i) for case in cases(self.plan) if case.arm != "original" for i in range(6)]
        self.assertCountEqual(actual, expected)
        indexed = dict(zip(actual, layers, strict=True))
        for case, row in self.conditions.items():
            if case.arm == "original":
                continue
            fits = [indexed[case, i] for i in range(6)]
            for field in LOSSES + ("distinct", "wins", "accepted_wins"):
                self.assertAlmostEqual(sum(float(fit[field] or 0) for fit in fits), float(row[field]))
            self.assertEqual(sum(int(fit["window_fallback_count"]) for fit in fits),
                             30 if case.arm.startswith("windows") else 0)
            for fit in fits:
                self.assertLessEqual(float(fit["backward_error"]), float(fit["tolerance"]))
                self.assertGreaterEqual(float(fit["optimized_loss"]), float(fit["calibration_loss"]))

    def test_matched_comparisons_include_the_shared_window_boundary(self):
        for case, row in self.conditions.items():
            if case.arm == "original":
                continue
            base = self.conditions[Case("static", case.width)]
            for field in ("ndcg_at_10", "recall_at_10", *LOSSES):
                delta = float(row[field]) - float(base[field])
                self.assertAlmostEqual(float(row[field + "_delta"]), delta)
                self.assertAlmostEqual(float(row[field + "_relative"]), delta / float(base[field]))
                if case.width == 920:
                    self.assertEqual(delta, 0)
        for arm, ndcg, recall in (("static", -0.001113, -0.001905),
                                  ("reversal_two_pass", -0.000828, -0.002381)):
            for field, difference in (("ndcg_at_10", ndcg), ("recall_at_10", recall)):
                deltas = [float(self.conditions[Case("windows_two_pass", b.retained_width)][field])
                          - float(self.conditions[Case(arm, b.retained_width)][field])
                          for b in self.plan.budgets.rows]
                self.assertEqual(round(mean(deltas), 6), difference)
