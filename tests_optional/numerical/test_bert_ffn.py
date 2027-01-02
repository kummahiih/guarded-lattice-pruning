"""Check masked FFN refits on synthetic arrays without importing a model stack."""

from math import erf
import unittest

import numpy as np

from guarded_lattice_pruning.bert_adapter import fit_ffn, retained_ids


class BertFFNTests(unittest.TestCase):
    def setUp(self):
        self.producer = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
        self.bias = np.array([3, -2, 1], dtype=np.float32)
        self.consumer = np.array([[1, 2, 4], [-3, 1, 2]], dtype=np.float32)
        self.rows = np.array([
            [[1, 2, 0], [1, 0, 1], [100, 0, 40]],
            [[0, 1, 0], [0, 1, 2], [0, 200, 30]],
        ], dtype=np.float32)
        self.mask = np.array([[1, 1, 0], [1, 1, 0]])
        self.inputs = self.producer, self.bias, self.consumer, self.rows, self.mask

    def test_one_common_width_and_distinct_original_ids(self):
        request = ((0, 2), (1, 2))
        self.assertEqual(retained_ids(request, blocks=2, width=3), request)
        for bad in (
            (), ((0,),), ((0,), (1,), (2,)), ((), ()), ((0,), (1, 2)),
            ((0, 2), (2, 1)), ((0, 2), (1, 1)), ((-1,), (0,)), ((0,), (3,)),
            ((False,), (2,)), ((1,), (2.0,)),
            (bytes([0, 2]), (0, 1)), ({0: 1}, (1,)), {(0,), (1,)},
        ):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                retained_ids(bad, blocks=2, width=3)

    def test_masked_refit_matches_direct_least_squares(self):
        before = tuple(x.copy() for x in self.inputs)
        keep = (0, 2)
        reduced = fit_ffn(*self.inputs, keep)
        self.assertEqual(reduced.valid_rows, 4)
        self.assertEqual(reduced.fit.retained, keep)
        rows = self.rows[:, :2].reshape(4, 3).astype(np.float64)
        target = rows @ self.consumer.T
        expected = np.linalg.lstsq(rows[:, keep], target, rcond=None)[0].T
        np.testing.assert_allclose(reduced.fit.weights, expected, atol=1e-12, rtol=1e-12)
        for actual, reference in (
            (reduced.producer_weight, self.producer[list(keep)]),
            (reduced.producer_bias, self.bias[list(keep)]),
            (reduced.consumer_weight, expected.astype(np.float32)),
        ):
            np.testing.assert_array_equal(actual, reference, strict=True)
        padded = np.zeros_like(self.consumer)
        padded[:, keep] = reduced.consumer_weight
        np.testing.assert_allclose(rows[:, keep] @ reduced.consumer_weight.T, rows @ padded.T)
        for actual, original in zip(self.inputs, before, strict=True):
            np.testing.assert_array_equal(actual, original)

    def test_full_width_preserves_both_projections(self):
        reduced = fit_ffn(*self.inputs[:4], self.mask.astype(bool), (0, 1, 2))
        np.testing.assert_array_equal(reduced.producer_weight, self.producer)
        np.testing.assert_array_equal(reduced.producer_bias, self.bias)
        np.testing.assert_array_equal(reduced.consumer_weight, self.consumer)
        self.assertEqual(reduced.fit.raw_loss, 0)

    def test_two_gelu_projections_match_zero_padded_refits(self):
        rng = np.random.default_rng(23)

        def values(*shape):
            return rng.normal(scale=0.25, size=shape).astype(np.float32)

        def activate(x, weight, bias):
            z = x @ weight.T + bias
            return (z * 0.5 * (1 + np.vectorize(erf)(z / np.sqrt(2)))).astype(np.float32)

        calibration = values(2, 3, 8)
        compact = padded = values(2, 4, 8)
        for ids in ((0, 2, 4, 5, 8, 11), (1, 3, 5, 6, 9, 10)):
            w, bias, consumer, offset = values(12, 8), values(12), values(8, 12), values(8)
            rows = activate(calibration, w, bias)
            block = fit_ffn(w, bias, consumer, rows, self.mask, ids, damping=1e-4)
            calibration = calibration + rows @ consumer.T + offset
            wide = np.zeros_like(consumer)
            wide[:, ids] = block.consumer_weight
            padded = padded + activate(padded, w, bias) @ wide.T + offset
            hidden = activate(compact, block.producer_weight, block.producer_bias)
            self.assertEqual(hidden.shape, (2, 4, 6))
            compact = compact + hidden @ block.consumer_weight.T + offset
            np.testing.assert_allclose(compact, padded, atol=2e-6, rtol=2e-5)

    def test_singular_requires_explicit_shift(self):
        self.rows.fill(1)
        with self.assertRaises(ValueError):
            fit_ffn(*self.inputs, (1, 2))
        reduced = fit_ffn(*self.inputs, (1, 2), damping=0.25)
        # Four valid rows give sqrt(4 * 0.25) times the identity as extra rows.
        design = np.vstack((np.ones((4, 3)), np.eye(3)))
        target = design @ self.consumer.T
        expected = np.linalg.lstsq(design[:, 1:], target, rcond=None)[0].T
        np.testing.assert_allclose(reduced.fit.weights, expected, atol=1e-12, rtol=1e-12)

    def test_invalid_masks_and_shapes(self):
        for mask in (self.mask.ravel(), self.mask[:, :-1], self.mask * 2,
                     -self.mask, np.zeros_like(self.mask)):
            with self.subTest(mask=mask), self.assertRaises((ValueError, TypeError)):
                fit_ffn(*self.inputs[:4], mask, (0, 2))
        for i in range(4):
            inputs = list(self.inputs)
            inputs[i] = inputs[i][:-1]
            with self.subTest(index=i), self.assertRaises((ValueError, TypeError)):
                fit_ffn(*inputs, (0, 2))
