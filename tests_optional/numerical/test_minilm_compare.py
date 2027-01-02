"""Exercise the GLP-25 comparison loop with invented tokens and toy encoders."""

from contextlib import contextmanager
import unittest

import numpy as np

from guarded_lattice_pruning.evaluation import matched_budgets
from guarded_lattice_pruning.minilm_preflight import trial_plan
from guarded_lattice_pruning.minilm_trial import Case, Inputs, compare


class MiniLMCompareTests(unittest.TestCase):
    def setUp(self):
        self.plan = trial_plan()._replace(budgets=matched_budgets(12))
        self.data = Inputs({"fit": (1, 2)}, {"validation": (3,)}, {"q": (4,)},
                           {f"d{i}": (i,) for i in range(10, 21)}, {"q": (("d20", 1),)})
        self.active = None
        self.closed = []

    @contextmanager
    def prepare(self, case, calibration, validation):
        self.assertIsNone(self.active)
        self.assertEqual(calibration, ((1, 2),))
        self.assertEqual(validation, ((3,),))
        self.active = case
        try:
            yield case
        finally:
            self.active = None
            self.closed.append(case)

    def test_coalesced_width_scored_on_reloaded_encoder_only(self):
        def reload(case):
            def encode(tokens):
                self.assertEqual(self.active, case)
                self.assertIn(tokens, ((4,), *self.data.corpus.values()))
                # Only the original ranks the relevant article above the ten distractors.
                positive = tokens == (20,) or (tokens == (4,) and case.arm == "original")
                return np.array([1. if positive else -1.], dtype=np.float32)
            return encode

        for case, result in compare(self.plan, self.data, self.prepare, reload):
            self.assertIsNone(self.active)
            expected = float(case.arm == "original")
            self.assertEqual((result.ndcg_at_10, result.recall_at_10), (expected, expected))
        self.assertEqual(self.closed, [Case("original", 12)] +
                         [Case(arm, 8) for arm in (*self.plan.arms, "greedy")])

    def test_load_failure_closes_export_and_stops_comparison(self):
        def reload(case):
            if case.arm == "static":
                raise OSError("failed reload")
            return lambda tokens: np.array([1.], dtype=np.float32)

        results = compare(self.plan, self.data, self.prepare, reload)
        self.assertEqual(next(results)[0], Case("original", 12))
        with self.assertRaisesRegex(OSError, "failed reload"):
            next(results)
        self.assertEqual(self.closed, [Case("original", 12), Case("static", 8)])
        self.assertIsNone(self.active)
        self.assertEqual(list(results), [])

    def test_query_id_in_calibration_fails_before_fit(self):
        data = self.data._replace(calibration={"q": (1, 2)})
        with self.assertRaisesRegex(ValueError, "overlapping"):
            next(compare(self.plan, data, self.prepare, self.fail))
        self.assertEqual(self.closed, [])
