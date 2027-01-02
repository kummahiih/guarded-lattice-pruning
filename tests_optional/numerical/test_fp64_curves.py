"""FP64 score and prefix checks against the exact and direct evaluators."""

import unittest
from fractions import Fraction
from itertools import chain
from unittest.mock import patch

import numpy as np

from guarded_lattice_pruning import numpy_backend as backend, static_order
from tools.reference_comparison import fixtures, matrix_case


def _cases():
    cases = fixtures()
    W, H, groups = cases["B"]
    cases["joint B"] = W, H, ((1, 0),)
    cases["zero regressor"] = ((1, 0),), H, groups
    for name in ("C-", "C+"):
        W, H, _ = cases[name]
        cases["pairs " + name] = W, H, ((2, 0), (3, 1))
    cases["two outputs"] = matrix_case(6, 3)
    return cases.items()


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11, equal_nan=False)


class FP64ParityTests(unittest.TestCase):
    def test_label_scores_and_order_against_exact_deletions(self):
        for name, (W, H, groups) in _cases():
            for eta in (Fraction(0), Fraction(1, 4)):
                with self.subTest(case=name, damping=eta):
                    metric = tuple(
                        tuple(x + eta * (i == j) for j, x in enumerate(row))
                        for i, row in enumerate(H)
                    )
                    order, scores = static_order(W, metric, groups)
                    result = backend.shared_static_order(
                        W, np.asarray(H, dtype=np.float64), groups, damping=float(eta),
                    )
                    self.assertEqual(result.order, order)
                    _close(result.scores, tuple(map(float, scores)))

    def test_every_prefix_and_fit_against_direct_refit(self):
        for name, (W, H, groups) in _cases():
            raw = np.asarray(H, dtype=np.float64)
            n = len(groups)
            ranks = range(n + 1)
            static, _ = static_order(W, H, groups)
            for eta in (0., 0.25):
                for order in dict.fromkeys((static, tuple(reversed(range(n))))):
                    with self.subTest(case=name, order=order, damping=eta):
                        curve = backend.sweep_losses(W, raw, groups, order, ranks, damping=eta)
                        self.assertEqual(curve.order, order)
                        self.assertEqual(len(curve.losses), n + 1)
                        self.assertEqual(curve.losses[0], 0.)
                        self.assertEqual(set(curve.fits), set(ranks))
                        for r in ranks:
                            ids = tuple(chain.from_iterable(groups[i] for i in order[:r]))
                            direct = backend.refit(W, raw, ids, damping=eta)
                            fit = curve.fits[r]
                            self.assertEqual(fit.retained, direct.retained)
                            self.assertEqual(fit.weights.shape, direct.weights.shape)
                            _close(fit.weights, direct.weights)
                            _close(fit.raw_loss, direct.raw_loss)
                            _close(fit.optimized_loss, direct.optimized_loss)
                            _close(curve.losses[r], direct.optimized_loss)

    def test_tiny_tail_survives_cancellation(self):
        # Subtracting the retained energy from the total would lose the unit term.
        W, H = [[1., 2.0**40]], np.eye(2)
        result = backend.sweep_losses(W, H, ((0,), (1,)), (0, 1))
        self.assertEqual(result.losses, (0., 1., 2.0**80))

    def test_exact_zero_adjustment_survives_cancellation(self):
        # 1 + 18 - 19 cancels exactly before division by the first pivot.
        H = [[2, 1, 18, 19], [1, 1024, 0, 0], [18, 0, 1024, 0], [19, 0, 0, 1024]]
        groups = ((0,), (1,), (2,), (3,))
        curve = backend.sweep_losses([[0, 1, 1, -1]], H, groups, (3, 2, 1, 0), (3,))
        np.testing.assert_array_equal(curve.fits[3].weights, [[0.]])
        _close(curve.losses[3], 3072.)
        self.assertIn(4, curve.audit.uncertain_ranks)

    def test_damped_singular_moment_gets_a_spectrum_check(self):
        W, H, groups = [[1, 1]], [[1, 1], [1, 1]], ((0,), (1,))
        static = backend.shared_static_order(W, H, groups, damping=1)
        curve = backend.sweep_losses(W, H, groups, (0, 1), (1,), damping=1)
        self.assertTrue(static.audit.spectrum_check)
        self.assertTrue(curve.audit.spectrum_check)
        _close(static.scores, (1.5, 1.5))
        _close(curve.losses, (0., 1.5, 6.))
        _close(curve.fits[1].raw_loss, 0.25)

    def test_solve_across_panels_and_last_partial_group_tile(self):
        H = np.eye(68) * 2
        H[0, 32] = H[32, 0] = H[32, 33] = H[33, 32] = 1.
        W = np.ones((2, 68))
        groups = tuple((i, i + 34) for i in range(34))
        order = tuple(reversed(range(34)))
        direct = backend.refit(W, H, groups[33])
        static = backend.shared_static_order(W, H, groups)
        curve = backend.sweep_losses(W, H, groups, order, (1,))
        _close(static.scores[33], direct.optimized_loss)
        _close(curve.losses[1], direct.optimized_loss)
        _close(curve.fits[1].weights, direct.weights)

    def test_close_distinct_scores_preserve_values_and_use_label_order(self):
        W, H = [[1 + 2.0**-49, 1, 2]], np.eye(3)
        scores = backend.shared_static_order(W, H, ((0,), (1,), (2,)))
        self.assertGreater(scores.scores[0], scores.scores[1])
        self.assertEqual(scores.audit.uncertain_groups, ((0, 1),))
        self.assertEqual(scores.order, (0, 1, 2))


class FP64ReuseTests(unittest.TestCase):
    def setUp(self):
        W, H, self.groups = matrix_case(6, 3)
        self.W = np.asarray(W, dtype=np.float64)
        self.H = np.asarray(H, dtype=np.float64)
        self.order = (2, 0, 1)

    def test_one_static_factor_and_no_full_inverse(self):
        with (
            patch.object(np.linalg, "cholesky", wraps=np.linalg.cholesky) as factor,
            patch.object(np.linalg, "eigvalsh", side_effect=AssertionError),
            patch.object(np.linalg, "solve", wraps=np.linalg.solve) as solve,
            patch.object(np.linalg, "inv", side_effect=AssertionError),
            patch.object(backend, "refit", side_effect=AssertionError),
        ):
            backend.shared_static_order(self.W, self.H, self.groups)
        shapes = [call.args[0].shape[-2:] for call in factor.call_args_list]
        self.assertEqual(shapes.count(self.H.shape), 1)
        self.assertEqual(shapes.count((2, 2)), 3)
        for call in solve.call_args_list:
            self.assertNotEqual(call.args[0].shape[-2:], self.H.shape)

    def test_factor_per_distinct_order_and_requested_fits_only(self):
        orders = (self.order, (1, 2, 0), list(self.order))
        before = self.W.copy(), self.H.copy()
        with (
            patch.object(np.linalg, "cholesky", wraps=np.linalg.cholesky) as factor,
            patch.object(backend, "_prefix_fit", wraps=backend._prefix_fit) as fit,
            patch.object(np.linalg, "eigvalsh", side_effect=AssertionError),
            patch.object(np.linalg, "solve", side_effect=AssertionError),
            patch.object(np.linalg, "inv", side_effect=AssertionError),
            patch.object(backend, "refit", side_effect=AssertionError),
        ):
            curves = backend.sweep_orders(self.W, self.H, self.groups, orders, (1, 1))
        self.assertIs(curves[0], curves[2])
        self.assertEqual(factor.call_count, 2)
        self.assertEqual(fit.call_count, 2)
        for curve, order, call in zip(curves[:2], orders[:2], factor.call_args_list, strict=True):
            self.assertEqual(curve.order, order)
            self.assertEqual(tuple(curve.fits), (1,))
            perm = tuple(chain.from_iterable(self.groups[i] for i in reversed(order)))
            np.testing.assert_array_equal(call.args[0], before[1][np.ix_(perm, perm)])
        np.testing.assert_array_equal(self.W, before[0])
        np.testing.assert_array_equal(self.H, before[1])

    def test_no_requested_fits(self):
        with patch.object(backend, "_prefix_fit", side_effect=AssertionError):
            result = backend.sweep_losses(self.W, self.H, self.groups, self.order)
        self.assertFalse(result.fits)

    def test_workspace_cap_precedes_factorization(self):
        for fn, args in (
            (backend.shared_static_order, ()),
            (backend.sweep_losses, (self.order, (0, 1, 2))),
        ):
            with self.subTest(function=fn.__name__):
                estimate = fn(self.W, self.H, self.groups, *args).audit.workspace_bytes
                self.assertGreater(estimate, 1)
                fn(self.W, self.H, self.groups, *args, max_workspace_bytes=estimate)
                with (
                    patch.object(np.linalg, "cholesky", side_effect=AssertionError),
                    patch.object(np.linalg, "eigvalsh", side_effect=AssertionError),
                    self.assertRaises(MemoryError),
                ):
                    fn(self.W, self.H, self.groups, *args, max_workspace_bytes=estimate - 1)

    def test_false_zero_losses_and_scores_are_rejected(self):
        W, H, groups = [[1e-200, 1.]], np.eye(2), ((0,), (1,))
        with self.assertRaises(ValueError):
            backend.shared_static_order(W, H, groups)
        with self.assertRaises(ValueError):
            backend.sweep_losses(W, H, groups, (0, 1))

    def test_invalid_inputs_and_failed_pivots(self):
        for fn, args in (
            (backend.shared_static_order, ()),
            (backend.sweep_losses, ((1, 0),)),
        ):
            with self.subTest(function=fn.__name__):
                W, groups = [[1., 1.]], ((0,), (1,))
                for H in ([[1, 1], [1, 1]], [[2, 1], [0, 1]], [[1, 0], [0, np.inf]]):
                    with self.assertRaises(ValueError):
                        fn(W, H, groups, *args)
                with self.assertRaises(ValueError):
                    fn(W, [[1, 2], [2, 1]], groups, *args, damping=3)
                with self.assertRaises(ValueError):
                    fn(W, np.eye(2), groups, *args, damping=-1)
                with self.assertRaises(ValueError):
                    fn(W, np.eye(2), ((0,), (0,)), *args)
                with self.assertRaises(TypeError):
                    fn(W, np.eye(2), ((0,), (True,)), *args)
                with (
                    patch.object(np.linalg, "cholesky", side_effect=np.linalg.LinAlgError),
                    self.assertRaises(ValueError),
                ):
                    fn(W, np.eye(2), groups, *args)

    def test_validate_all_orders_and_budgets_up_front(self):
        for orders, budgets, error in (
            ((), (), ValueError),
            ((self.order, (0, 0, 2)), (), ValueError),
            (((0, 1, False),), (), TypeError),
            ((self.order,), (1, 4), ValueError),
            ((self.order,), (True,), TypeError),
        ):
            with (
                self.subTest(orders=orders, budgets=budgets),
                patch.object(np.linalg, "cholesky", side_effect=AssertionError),
                self.assertRaises(error),
            ):
                backend.sweep_orders(self.W, self.H, self.groups, orders, budgets)
