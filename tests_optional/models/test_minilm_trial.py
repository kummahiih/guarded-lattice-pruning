"""Offline GLP-25 rehearsal on the generated GLP-23 BERT only."""

from contextlib import contextmanager
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import test_bert_adapter as bert
from guarded_lattice_pruning.evaluation import matched_budgets
from guarded_lattice_pruning.minilm_preflight import trial_plan
from guarded_lattice_pruning.minilm_trial import Case, Inputs, cases, compare


def _check_launch():
    if os.environ.get("GLP25_LOCAL_DEV") == "1":
        if "GLP_FRAMEWORK_PROFILE" in os.environ or "GLP_FRAMEWORK_INVENTORY" in os.environ:
            raise RuntimeError("Run desktop development separately from a GLP-22 review")
        print("GLP-25 local development only (synthetic CPU BERT, no pretrained data)",
              file=sys.stderr)
    elif os.environ.get("GLP23_LOCAL_DEV") == "1":
        raise RuntimeError("GLP23_LOCAL_DEV applies only to the GLP-23 tests")
    else:
        bert._check_launch()


def setUpModule():
    _check_launch()
    bert._setup_fixture()


def _example(ids):
    return [list(ids) + [0] * (6 - len(ids))]


class TrialTests(bert.StockReloadMixin, unittest.TestCase):
    def setUp(self):
        plan = trial_plan()
        self.plan = plan._replace(budgets=matched_budgets(12),
                                  measurement=plan.measurement._replace(sequence_length=6))
        self.data = Inputs(
            {str(i): tuple(t for t in row if t) for i, row in enumerate(bert.CALIBRATION)},
            {"v": (14, 15, 16, 17)}, {"q": (18, 19)},
            {f"d{i}": (20 + i, 31, 32) for i in range(11)}, {"q": (("d0", 1),)},
        )
        self.teacher = bert._fixture()
        self.sizes = {}

    @contextmanager
    def prepare(self, case, calibration, validation):
        from guarded_lattice_pruning._minilm_bert import prepare_bert

        self.assertEqual(calibration, tuple(self.data.calibration.values()))
        self.assertEqual(validation, tuple(self.data.validation.values()))
        model, fits = prepare_bert(self.teacher, self.plan, case, calibration, validation)
        self.assertEqual(len(fits), 0 if case.arm == "original" else 2)
        self.assertEqual(bert._parameters(model), 1720 - 34 * (12 - case.width))
        for layer, fit in zip(model.encoder.layer, fits):
            self.assertEqual(tuple(layer.intermediate.dense.weight.shape), (case.width, 8))
            bert.torch.testing.assert_close(layer.output.dense.weight,
                                            bert.torch.tensor(fit.weights), rtol=0, atol=0)
        yield case, model

    def reload(self, export):
        import numpy as np
        from guarded_lattice_pruning._minilm_retrieval import embedding

        case, model = export
        print(f"GLP-25 fixture arm {case.arm}", flush=True)
        sequences = [s for rows in self.data[1:4] for s in rows.values()]
        examples = [_example(ids) for ids in sequences]
        base = Path(self.enterContext(TemporaryDirectory()))
        sizes, outputs = self.reload_fixture(model, base, case.width, examples)
        self.sizes[case] = sum(sizes.values())
        vectors = {ids: embedding(np.array(hidden, dtype=np.float32), np.array(example) != 0)
                   for ids, example, (hidden, _) in zip(sequences, examples, outputs, strict=True)}
        return vectors.__getitem__

    def test_compare_stock_reloads_across_all_orders(self):
        before = {name: tensor.clone() for name, tensor in self.teacher.state_dict().items()}
        results = dict(compare(self.plan, self.data, self.prepare, self.reload))
        self.assertEqual(tuple(results), cases(self.plan))
        self.assertEqual(len(results), 9)  # Original, seven arms at width 8 and greedy.
        for case, score in results.items():
            self.assertEqual(set(score.per_query), {"q"})
            self.assertIn(score.recall_at_10, (0., 1.))
            if case.arm != "original":
                self.assertLess(self.sizes[case], self.sizes[Case("original", 12)])
        for name, tensor in self.teacher.state_dict().items():
            self.assertTrue(bert.torch.equal(tensor, before[name]))
        for layer in self.teacher.encoder.layer:
            self.assertFalse(layer.output.dense._forward_pre_hooks)

    def test_failed_reload_does_not_score_the_teacher(self):
        with patch.object(self, "reload_fixture", side_effect=ValueError("rejected export")):
            with self.assertRaisesRegex(ValueError, "rejected export"):
                next(compare(self.plan, self.data, self.prepare, self.reload))
        self.assertFalse(self.sizes)

    def test_overlapping_example_fails_before_fit(self):
        bad = self.data._replace(queries={"0": (18, 19)})
        with self.assertRaisesRegex(ValueError, "overlapping"):
            next(compare(self.plan, bad, self.prepare, self.reload))
