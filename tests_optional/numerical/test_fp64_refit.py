"""Differential checks for the reviewed CPU numerical environment."""

import unittest
from fractions import Fraction
from itertools import chain, combinations
from unittest.mock import patch

import numpy as np

from guarded_lattice_pruning import refit as exact_refit
from guarded_lattice_pruning.numpy_backend import calibration_moment, refit
from tools.reference_comparison import fixtures, matrix_case
from tools.reference_networks import NETWORKS


def _cases():
    cases = fixtures()
    for name in ("A", "B", "C-", "C+", "E"):
        yield name, cases[name]
    W, H, groups = cases["B"]
    yield "grouped B", (W, H, ((1, 0),))
    yield "zero regressor", (((1, 0),), H, groups)
    yield "two outputs", matrix_case(6, 3)


def _masks(groups):
    for rank in range(len(groups) + 1):
        for subset in combinations(groups, rank):
            yield tuple(chain.from_iterable(subset))


class RefitParityTests(unittest.TestCase):
    def check_error(self, name, actual, expected):
        target = np.asarray(expected, dtype=np.float64)
        np.testing.assert_allclose(actual, target, rtol=1e-9, atol=1e-11)
        delta = np.abs(np.asarray(actual).ravel() - target.ravel())
        scale = np.abs(target.ravel())
        relative = delta[scale > 0] / scale[scale > 0]
        absolute_max, relative_max = self.errors.get(name, (0, 0))
        self.errors[name] = (
            max(absolute_max, delta.max(initial=0)),
            max(relative_max, relative.max(initial=0)),
        )

    def check_fit(self, W, H, deleted, eta):
        metric = tuple(
            tuple(x + eta * (i == j) for j, x in enumerate(row))
            for i, row in enumerate(H)
        )
        keep, rows, optimum = exact_refit(W, metric, deleted)
        raw = np.asarray(H, dtype=np.float64)
        fit = refit(W, raw, deleted, damping=float(eta))
        np.testing.assert_array_equal(raw, np.asarray(H, dtype=np.float64))
        self.assertEqual(fit.retained, keep)
        self.assertEqual(fit.damping, float(eta))
        self.assertEqual(fit.weights.dtype, np.float64)
        self.assertEqual(fit.weights.shape, (len(W), len(keep)))
        self.check_error("coefficients", fit.weights, rows)
        self.check_error("optimized loss", fit.optimized_loss, optimum)
        norm_squared = 0
        for row, compact in zip(W, rows, strict=True):
            padded = dict(zip(keep, compact, strict=True))
            norm_squared += sum((x - padded.get(i, 0)) ** 2 for i, x in enumerate(row))
        self.check_error("raw loss", fit.raw_loss, optimum - eta * norm_squared)

        # Audit the returned coefficients, including the removed columns.
        residual = np.array(W, dtype=np.float64)
        residual[:, list(keep)] -= fit.weights
        raw_loss = np.trace(residual @ raw @ residual.T)
        np.testing.assert_allclose(fit.raw_loss, raw_loss, rtol=1e-9, atol=1e-11)
        penalized = fit.raw_loss + float(eta) * np.sum(residual ** 2)
        np.testing.assert_allclose(fit.optimized_loss, penalized, rtol=1e-9, atol=1e-11)

    def test_all_group_masks_with_and_without_damping(self):
        self.errors = {}
        for name, (W, H, groups) in _cases():
            for deleted in _masks(groups):
                for eta in (Fraction(0), Fraction(1, 4)):
                    with self.subTest(case=name, deleted=deleted, damping=eta):
                        self.check_fit(W, H, deleted, eta)
        for name, (absolute, relative) in self.errors.items():
            print(f"{name} max absolute {absolute:.6g}, max relative (nonzero) {relative:.6g}")


class CalibrationParityTests(unittest.TestCase):
    def test_d_and_e_uneven_partitions_and_forward_loss(self):
        cases = fixtures()
        for name, deleted in (("D", (0, 1)), ("E", (0, 1, 2))):
            W, H, _ = cases[name]
            rows = np.array(NETWORKS[name][-1], dtype=np.float64)
            expected = np.asarray(H, dtype=np.float64)
            if name == "E":  # E records a sum, D already records a mean.
                expected /= len(rows)
            for size, batches in (
                (64, (rows,)), (1, (rows,)), (3, (rows[:1], rows[1:5], rows[5:])),
            ):
                with self.subTest(case=name, chunk_rows=size):
                    moment = calibration_moment(iter(batches), chunk_rows=size)
                    self.assertEqual(moment.valid_rows, len(rows))
                    self.assertEqual(moment.raw.dtype, np.float64)
                    np.testing.assert_allclose(moment.raw, expected, rtol=1e-9, atol=1e-11)
                    fit = refit(W, moment.raw, deleted, damping=0.25)
                    predicted = rows[:, fit.retained] @ fit.weights.T
                    target = rows @ np.asarray(W).T
                    mse = np.sum((target - predicted) ** 2) / len(rows)
                    np.testing.assert_allclose(fit.raw_loss, mse, rtol=1e-9, atol=1e-11)
                    np.testing.assert_allclose(moment.raw, expected, rtol=1e-9, atol=1e-11)

    def test_widen_before_product_and_consume_reused_buffer(self):
        def batches():
            buffer = np.array([[4097, 1]], dtype=np.float32)
            yield buffer
            buffer.fill(0)
            yield buffer

        # Squaring 4097 in FP32 would lose the low bit.
        moment = calibration_moment(batches())
        expected = np.array([[4097**2, 4097], [4097, 1]]) / 2
        np.testing.assert_array_equal(moment.raw, expected)


class RefitSafeguardTests(unittest.TestCase):
    def test_singular_design_requires_explicit_sufficient_damping(self):
        raw = calibration_moment([[[1, 1], [1, 1]]]).raw
        for deleted in ((), (0,), (1, 0)):
            for eta in (0, 1e-14):
                with self.subTest(deleted=deleted, eta=eta), self.assertRaisesRegex(
                    ValueError, "rank"
                ):
                    refit([[1, 1]], raw, deleted, damping=eta)
        fit = refit([[1, 1]], raw, (0,), damping=1)
        self.assertEqual(fit.audit.raw_rank, 1)
        self.assertAlmostEqual(fit.audit.reciprocal_condition, 1 / 3)
        np.testing.assert_array_equal(fit.weights, [[1.5]])
        self.assertEqual(fit.raw_loss, 0.25)
        self.assertEqual(fit.optimized_loss, 1.5)
        np.testing.assert_array_equal(raw, np.ones((2, 2)))

    def test_nearly_dependent_design_abstains_before_solving(self):
        raw = calibration_moment([[[1, 1], [0, 1e-5]]]).raw
        with patch.object(np.linalg, "solve") as solve:
            with self.assertRaisesRegex(ValueError, "rcond"):
                refit([[1, 1]], raw, (0,))
            solve.assert_not_called()

    def test_roundoff_cleanup_diagnostics_and_input_preservation(self):
        W = np.array([[1., 1.], [0., 0.]])
        H = np.array([[2., 1. + 1e-15], [1., 2.]])
        before = W.copy(), H.copy()
        fit = refit(W, H, (0,))
        audit = fit.audit
        self.assertEqual(audit.raw_rank, 2)
        self.assertGreater(audit.symmetry_error, 0)
        self.assertLessEqual(audit.symmetry_error, audit.tolerance)
        self.assertAlmostEqual(audit.min_relative_pivot, 0.75)
        self.assertAlmostEqual(audit.reciprocal_condition, 1 / 3)
        self.assertGreater(audit.reciprocal_condition, audit.rank_tolerance)
        self.assertLessEqual(audit.residual_norm, 1e-14)
        self.assertLessEqual(audit.backward_error, audit.tolerance)
        np.testing.assert_array_equal(W, before[0])
        np.testing.assert_array_equal(H, before[1])

    def test_rank_is_relative_to_moment_scale(self):
        fit = refit([[1, 0]], np.array([[2, 1], [1, 2]]) * 1e-100, (0,))
        self.assertEqual(fit.audit.raw_rank, 2)
        self.assertAlmostEqual(fit.weights[0, 0], 0.5)

    def test_damping_cannot_hide_invalid_raw_moments(self):
        for H in ([[1, 2], [2, 1]], [[2, 1], [0, 2]], np.zeros((2, 2))):
            for deleted in ((), (0,), (0, 1)):
                with self.subTest(H=H, deleted=deleted), self.assertRaises(ValueError):
                    refit([[1, 1]], H, deleted, damping=3)

    def test_bad_solve_in_a_small_output_is_detected(self):
        # The first column is correct but would dominate a global norm.
        W = [[1e15, 1e15], [1, 1]]
        with patch.object(np.linalg, "solve", return_value=np.array([[5e14, 0.]])):
            with self.assertRaisesRegex(ValueError, "backward error"):
                refit(W, [[2, 1], [1, 2]], (0,))

    def test_stored_weight_loses_compensation(self):
        # The correct adjustment 1/2 is too small to store alongside 1e20.
        with self.assertRaisesRegex(ValueError, "backward error"):
            refit([[1e20, 1]], [[2, 1], [1, 2]], (1,))

    def test_numerical_failure_abstains(self):
        for operation in ("eigvalsh", "cholesky", "solve"):
            with self.subTest(operation=operation), patch.object(
                np.linalg, operation, side_effect=np.linalg.LinAlgError
            ), self.assertRaises(ValueError):
                refit([[1, 1]], np.eye(2), (1,))

    def test_nonfinite_data_and_overflow(self):
        for x in (np.nan, np.inf, -np.inf):
            with self.subTest(value=x):
                with self.assertRaises(ValueError):
                    calibration_moment([[[1]], [[x]]])
                with self.assertRaises(ValueError):
                    refit([[x, 1]], np.eye(2), (0,))
                with self.assertRaises(ValueError):
                    refit([[1, 1]], [[x, 0], [0, 1]], (0,))
        with self.assertRaises(ValueError):
            calibration_moment([[[1e308]]])
        with self.assertRaises(ValueError):
            refit([[1e308]], [[1]], (0,))

    def test_invalid_damping(self):
        for eta in (-1, np.inf, np.nan, 10**400, Fraction(-1, 10**400)):
            with self.assertRaises(ValueError):
                refit([[1]], [[1]], (), damping=eta)
        for eta in (True, "1", 1j):
            with self.assertRaises(TypeError):
                refit([[1]], [[1]], (), damping=eta)

    def test_invalid_shapes_types_and_coordinate_ids(self):
        for W, H in (([], [[1]]), ([[1]], [1]), ([[1, 2]], [[1]]), ([[1]], [[[1]]])):
            with self.assertRaises(ValueError):
                refit(W, H, ())
        for invalid in (True, 1j, "1", object()):
            with self.assertRaises(TypeError):
                refit([[invalid]], [[1]], ())
        for ids in ((-1,), (1,), (0, 0)):
            with self.assertRaises(ValueError):
                refit([[1]], [[1]], ids)
        with self.assertRaises(TypeError):
            refit([[1]], [[1]], (False,))

    def test_invalid_streams_and_chunk_sizes(self):
        for batches in ([], [np.empty((0, 2))], [[1]], [[[]]], [[[1]], [[2, 3]]]):
            with self.assertRaises(ValueError):
                calibration_moment(batches)
        with self.assertRaises(ValueError):
            calibration_moment([[[1]]], chunk_rows=0)
        with self.assertRaises(TypeError):
            calibration_moment([[[1]]], chunk_rows=True)
