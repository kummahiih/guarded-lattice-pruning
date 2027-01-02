"""GLP-25 schedule, split isolation and coverage with invented measurements."""

import unittest

from guarded_lattice_pruning._minilm_timing import TimingRun
from guarded_lattice_pruning.evaluation import matched_budgets
from guarded_lattice_pruning.minilm_preflight import trial_plan
from guarded_lattice_pruning.minilm_trial import (
    Case, Inputs, Observation, calibration_draw, cases, check_measurements,
)


DATA = Inputs({"a": (1, 2)}, {"v": (3,)}, {"q": (4,)}, {"d": (5,)}, {"q": (("d", 1),)})


class TrialInputTests(unittest.TestCase):
    def test_deduplicate_widths_and_limit_greedy_to_small_sites(self):
        plan = trial_plan()
        self.assertEqual(len(cases(plan)), 1 + 7 * 7)
        self.assertNotIn("greedy", {case.arm for case in cases(plan)})
        small = plan._replace(budgets=matched_budgets(12))
        self.assertEqual(cases(small), (Case("original", 12),) + tuple(
            Case(arm, 8) for arm in plan.arms + ("greedy",)
        ))

    def test_draw_checks_every_split_and_test_reference(self):
        self.assertEqual(calibration_draw(DATA, 256).examples, ((1, 2),))
        for change in (dict(calibration=DATA.queries), dict(validation=DATA.corpus),
                       dict(validation={}), dict(queries={"q": (1, 0)}),
                       dict(judgments={}), dict(judgments={"q": (("x", 1),)})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                calibration_draw(DATA._replace(**change), 256)

    def test_stop_before_first_overflow_instead_of_truncating_or_skipping(self):
        prefix = {str(i): (i + 1,) * 256 for i in range(63)}
        prefix["last"] = (64,) * 255
        draw = calibration_draw(DATA._replace(calibration=prefix), 256)
        self.assertEqual(draw.valid_tokens, 16383)
        for extra in ({"next": (1, 2), "short": (1,)}, {"next": (3, 4)}):
            self.assertEqual(calibration_draw(DATA._replace(calibration=prefix | extra), 256), draw)
        full = calibration_draw(DATA._replace(calibration=prefix | {"short": (1,)}), 256)
        self.assertEqual(full.valid_tokens, 16384)
        self.assertNotEqual(full.sha256, draw.sha256)


class TrialReportTests(unittest.TestCase):
    def setUp(self):
        counts = {Case("original", 1536): 22713216, Case("static", 1384): 22011888,
                  Case("windows_two_pass", 1384): 22011888, Case("static", 1232): 21310560,
                  Case("static", 1072): 20572320}
        self.rows = {k: Observation(n, 4*n, 300, 1 << 30, 2.0, 1000, 0.4, 0.5,
                                    0.1, 0.2, 0.11, 0, 0, 0, (), True)
                     for k, n in counts.items()}
        self.excluded = {k: "failed load" for k in cases(trial_plan()) if k not in counts}
        self.times = {k: (TimingRun(1.0, (0.01,) * 100, 1 << 29),) * 5 for k in counts}
        self.key = Case("static", 1072)

    def test_measured_or_explicitly_excluded(self):
        result = check_measurements(self.rows, self.excluded, self.times)
        self.assertEqual(result.keys(), self.rows.keys())
        self.assertEqual(result[self.key].paired_deltas, (0.0,) * 5)
        missing = next(iter(self.excluded))
        for exclusions in ({}, self.excluded | {missing: " "}, self.excluded | {self.key: "bad"}):
            with self.assertRaisesRegex(ValueError, "coverage"):
                check_measurements(self.rows, exclusions, self.times)
        del self.times[self.key]
        with self.assertRaisesRegex(ValueError, "coverage"):
            check_measurements(self.rows, self.excluded, self.times)

    def test_require_three_distinct_smaller_files_even_with_multiple_arms(self):
        base = self.rows[Case("original", 1536)]
        self.rows[self.key] = self.rows[self.key]._replace(weights_bytes=base.weights_bytes)
        with self.assertRaisesRegex(ValueError, "three distinct"):
            check_measurements(self.rows, self.excluded, self.times)

    def test_reject_incomplete_or_inconsistent_measurements(self):
        for change in (dict(ndcg_at_10=None), dict(recall_at_10=1.1), dict(stock_reloaded=False),
                       dict(calibration_loss=float("nan")), dict(validation_loss=-1),
                       dict(parameters=1), dict(config_bytes=0), dict(accepted_wins=1),
                       dict(preparation_peak_bytes=7 << 30),
                       dict(fallbacks=("",)), dict(preparation_seconds=float("inf"))):
            rows = self.rows | {self.key: self.rows[self.key]._replace(**change)}
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_measurements(rows, self.excluded, self.times)


class TrialLaunchTests(unittest.TestCase):
    def test_only_explicit_development_allows_the_generated_fixture_without_review(self):
        from contextlib import redirect_stderr
        from io import StringIO
        import os
        from pathlib import Path
        import runpy
        import sys
        from unittest.mock import patch

        models = Path(__file__).resolve().parents[1] / "tests_optional/models"
        with patch.object(sys, "path", [str(models), *sys.path]):
            check = runpy.run_path(str(models / "test_minilm_trial.py"))["_check_launch"]
        for env in ({}, {"GLP23_LOCAL_DEV": "1"}, {"GLP25_LOCAL_DEV": "yes"},
                    {"GLP25_LOCAL_DEV": "1", "GLP_FRAMEWORK_INVENTORY": "external.json"},
                    {"GLP25_LOCAL_DEV": "1", "GLP_FRAMEWORK_PROFILE": "external.json"}):
            with patch.dict(os.environ, env, clear=True), self.assertRaises(RuntimeError):
                check()
        output = StringIO()
        with patch.dict(os.environ, {"GLP25_LOCAL_DEV": "1"}, clear=True), redirect_stderr(output):
            check()
        self.assertIn("synthetic CPU BERT", output.getvalue())
