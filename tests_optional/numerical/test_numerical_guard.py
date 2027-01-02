"""Numerical window decisions, full-layer comparisons and stored fit checks."""

import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np

import guarded_lattice_pruning as glp
from guarded_lattice_pruning import numpy_backend as backend
from tools.reference_comparison import fixtures, matrix_case, swap_order


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11, equal_nan=False)


class NumericalGuardParityTests(unittest.TestCase):
    def check_windows(self, inputs, size, guard, damping=0):
        W, H, groups = inputs
        metric = tuple(
            tuple(x + damping * (i == j) for j, x in enumerate(row))
            for i, row in enumerate(H)
        )
        proposal, _ = glp.window_order(W, metric, groups, size)
        exact = glp.plan(W, metric, groups, (), candidate=proposal, guard=guard)
        ranks = range(len(groups) + 1)
        raw = np.asarray(H, dtype=np.float64)
        result = backend.plan(
            W, raw, groups, ranks, window_size=size, guard=guard, damping=damping,
        )
        self.assertIsNone(result.fallback_reason)
        self.assertEqual(result.static_order, exact.static_order)
        self.assertEqual(result.candidate_order, proposal)
        self.assertEqual(result.order, exact.order)
        for field in ("static_losses", "candidate_losses", "losses"):
            _close(getattr(result, field), tuple(map(float, getattr(exact, field))))

        starts = range(0, len(groups), size)
        for start, window in zip(starts, result.audit.windows, strict=True):
            self.assertEqual(window.static_order, exact.static_order[start:start + size])
            self.assertEqual(window.order, proposal[start:start + size])
            self.assertCountEqual(window.order, window.static_order)
            if window.fallback_reason is not None:
                self.assertEqual(window.order, window.static_order)

        self.assertEqual(set(result.fits), set(ranks))
        previous = set()
        for r, source in zip(ranks, result.audit.sources, strict=True):
            selected = set(result.order[:r])
            if r:
                self.assertLess(previous, selected)
            previous = selected
            static = set(exact.static_order[:r])
            other = set(proposal[:r])
            self.assertEqual(source, "static" if selected == static else "candidate")
            self.assertEqual(selected, static if source == "static" else other)
            self.assertLessEqual(result.losses[r], result.static_losses[r])
            if static == other:
                self.assertEqual(result.candidate_losses[r], result.static_losses[r])

            deleted = tuple(i for j in result.order[:r] for i in groups[j])
            direct = backend.refit(W, raw, deleted, damping=damping)
            fit = result.fits[r]
            self.assertEqual(fit.retained, direct.retained)
            self.assertEqual(fit.damping, damping)
            _close(fit.weights, direct.weights)
            _close(fit.raw_loss, direct.raw_loss)
            _close(fit.optimized_loss, direct.optimized_loss)
            _close(result.losses[r], direct.optimized_loss)
        return result

    def test_both_guards_match_exact_windows_at_every_rank(self):
        cases = fixtures()
        sizes = {"A": 3, "C-": 4, "C+": 4, "E": 5, "F": 3, "G-condition": 2, "G-tie": 2}
        for name, size in sizes.items():
            for guard in ("two_pass", "segment"):
                with self.subTest(case=name, guard=guard):
                    self.check_windows(cases[name], size, guard)

    def test_all_window_sizes_with_and_without_damping(self):
        cases = fixtures() | {"two outputs": matrix_case(10, 5)}
        for name, (W, H, groups) in cases.items():
            raw = np.asarray(H, dtype=np.float64)
            for eta in (Fraction(0), Fraction(1, 4)):
                metric = tuple(
                    tuple(x + eta * (i == j) for j, x in enumerate(row))
                    for i, row in enumerate(H)
                )
                for size in range(1, 9):
                    with self.subTest(case=name, size=size, damping=eta):
                        expected, _ = glp.window_order(W, metric, groups, size)
                        plan = backend.plan(W, raw, groups, window_size=size, damping=float(eta))
                        self.assertEqual(plan.candidate_order, expected)
                        self.assertFalse(any(w.fallback_reason for w in plan.audit.windows))
                        self.assertFalse(plan.fits)

    def test_damping_changes_first_window_with_interleaved_pairs_and_two_outputs(self):
        inputs = matrix_case(10, 5)
        ordinary = self.check_windows(inputs, 3, "two_pass")
        damped = self.check_windows(inputs, 3, "two_pass", damping=4)
        self.assertEqual(ordinary.candidate_order[:3], (0, 2, 1))
        self.assertEqual(damped.candidate_order[:3], (2, 1, 0))
        self.assertEqual(damped.audit.sources[4], "candidate")

    def test_static_only_and_matched_window_swaps_use_the_same_metric(self):
        W, H, groups = fixtures()["E"]
        args = W, np.asarray(H, dtype=np.float64), groups, (3, 0, 3)
        static = backend.plan(*args, candidate=None)
        self.assertIsNone(static.candidate_order)
        self.assertIsNone(static.candidate_losses)
        self.assertIsNone(static.fallback_reason)
        self.assertEqual(static.audit.windows, ())
        self.assertEqual(static.audit.sources, ("static",) * 6)
        self.assertEqual(static.order, static.static_order)
        self.assertEqual(set(static.fits), {0, 3})
        _close(static.losses[3], 103 / 4)

        swaps = swap_order(static.order, 2)
        supplied = backend.plan(*args, candidate=swaps)
        windows = backend.plan(*args, window_size=2)
        self.assertEqual(supplied.audit.windows, ())
        self.assertEqual(supplied.candidate_order, swaps)
        self.assertNotEqual(swaps, windows.candidate_order)
        _close(supplied.candidate_losses, tuple(map(float, glp.loss_curve(W, H, groups, swaps))))
        for result in (supplied, windows):
            self.assertEqual(result.static_losses, static.losses)
            self.assertEqual(result.order, (0, 1, 2, 3, 4))
            _close(result.fits[3].optimized_loss, 20)


class WindowSafeguardTests(unittest.TestCase):
    def test_singular_local_block_keeps_the_original_labels(self):
        # A truly singular full moment would already fail baseline validation.
        from guarded_lattice_pruning._fp64_windows import _window

        window = _window(np.ones((1, 2)), np.ones((2, 2)), (4, 1), 1e-12)
        self.assertEqual(window.order, (4, 1))
        self.assertIn("singular", window.fallback_reason)

    def test_unresolved_slope_is_distinct_from_a_structural_tie(self):
        W, groups = [[1, 1]], ((0,), (1,))
        tie = backend.plan(W, np.eye(2), groups)
        close = backend.plan(W, np.diag([1., 1. + 2.**-49]), groups)
        self.assertIsNone(tie.audit.windows[0].fallback_reason)
        self.assertIn("unresolved", close.audit.windows[0].fallback_reason)
        self.assertEqual(close.candidate_order, close.static_order)
        self.assertIs(close.candidate_losses, close.static_losses)
        shifted = backend.plan(W, np.diag([1., 1. + 2.**-52]), groups, damping=1)
        self.assertIn("unresolved", shifted.audit.windows[0].fallback_reason)

    def test_rounded_conditional_tie_is_unresolved(self):
        # After conditioning, 4 - 2**-56 and 4 coincide in FP64.
        H = np.diag([1., 2., 4., 4., 8.])
        H[0, 3] = H[3, 0] = 2.**-28
        H[3, 4] = H[4, 3] = 2.
        result = backend.plan([[1] * 5], H, tuple((i,) for i in range(5)), window_size=2)
        second = result.audit.windows[1]
        self.assertEqual(second.order, (3, 2))
        self.assertIn("unresolved", second.fallback_reason)

    def test_zero_scale_affects_only_its_window(self):
        # Even after a zero-scale fallback the next window must condition
        # on the earlier deleted coordinates.
        _, H, groups = fixtures()["G-condition"]
        result = backend.plan([[1, 1, 1, 0]], H, groups, (1,), window_size=2)
        first, second = result.audit.windows
        self.assertIn("zero", first.fallback_reason)
        self.assertEqual(first.order, (3, 0))
        self.assertIsNone(second.fallback_reason)
        self.assertEqual(second.order, (2, 1))
        self.assertEqual(result.fits[1].optimized_loss, 0.)

    def test_large_scale_uses_log_costs(self):
        W, H, groups = fixtures()["A"]
        # The determinant of the scaled full block overflows FP64.
        result = backend.plan(np.asarray(W) * 1e90, H, groups)
        self.assertIsNone(result.audit.windows[0].fallback_reason)
        self.assertEqual(result.candidate_order, (1, 0, 2))
        _close(result.losses[2] / 1e180, 38 / 9)

    def test_invalid_requests_fail_before_scoring(self):
        for options, error in (
            (dict(window_size=0), ValueError), (dict(window_size=9), ValueError),
            (dict(window_size=True), TypeError), (dict(export_dtype=np.int32), ValueError),
            (dict(guard="bad"), ValueError), (dict(candidate="exact"), ValueError),
            (dict(candidate=(1, 1, 0)), ValueError), (dict(budgets=(2, 4)), ValueError),
            (dict(numerical=backend.NumericalPolicy(-1)), ValueError),
            (dict(max_workspace_bytes=1), MemoryError),
        ):
            with (
                self.subTest(options=options), self.assertRaises(error),
                patch.object(backend, "shared_static_order", side_effect=AssertionError),
            ):
                backend.plan(*fixtures()["A"], **options)


class NumericalSelectionTests(unittest.TestCase):
    def test_sparse_exports_share_identical_masks(self):
        args = fixtures()["C-"]
        with (
            patch.object(backend, "refit", side_effect=AssertionError),
            patch.object(backend, "_prefix_fit", wraps=backend._prefix_fit) as solve,
        ):
            result = backend.plan(*args, (3, 0, 1, 3))
            self.assertEqual(solve.call_count, 3)
            for rank in (0, 1, 3, 4):
                self.assertEqual(result.candidate_losses[rank], result.static_losses[rank])
            self.assertEqual(result.audit.sources[2], "candidate")
            self.assertNotIn(2, result.fits)
            same = backend.plan(*args, candidate=result.static_order)
            self.assertEqual(len(same.audit.curves), 1)
            self.assertIs(same.static_losses, same.candidate_losses)
            self.assertEqual(solve.call_count, 3)

    def test_distinct_near_tie_rechecks_both_masks_and_vetoes_gain(self):
        args = [[1 + 2.**-49, 1]], np.eye(2), ((0,), (1,))
        with patch.object(backend, "refit", wraps=backend.refit) as direct:
            result = backend.plan(*args, candidate=(1, 0), damping=0.25)
        self.assertEqual([call.args[2] for call in direct.call_args_list], [(0,), (1,)])
        self.assertTrue(all(call.kwargs["damping"] == 0.25 for call in direct.call_args_list))
        self.assertLess(result.candidate_losses[1], result.static_losses[1])
        self.assertEqual(result.audit.rechecked_ranks, (1,))
        self.assertEqual(result.audit.vetoed_ranks, (1,))
        self.assertEqual(result.audit.recheck_residuals[1], (0., 0.))
        self.assertEqual(result.audit.sources, ("static",) * 3)

    def test_bad_baseline_abstains_but_failed_challenger_uses_static(self):
        with self.assertRaises(ValueError):
            backend.plan([[1, 1]], np.ones((2, 2)), ((0,), (1,)))
        args = fixtures()["A"]
        failure = ValueError("unreliable sweep")
        with patch.object(backend, "sweep_losses", side_effect=failure):
            with self.assertRaisesRegex(ValueError, "unreliable sweep"):
                backend.plan(*args)
        baseline = backend.sweep_losses(*args, (0, 2, 1), (2,))
        with patch.object(backend, "sweep_losses", side_effect=[baseline, failure]):
            plan = backend.plan(*args, (2,))
        self.assertIn("candidate sweep", plan.fallback_reason)
        self.assertEqual(plan.audit.sources, ("static",) * 4)
        self.assertEqual(plan.order, plan.static_order)
        self.assertIsNone(plan.candidate_losses)
        _close(plan.fits[2].optimized_loss, 23.)

    def test_failed_direct_rechecks_preserve_earlier_vetoes(self):
        args = [[1] * 4], np.eye(4), tuple((i,) for i in range(4))
        failure = ValueError("unreliable solve")
        with patch.object(backend, "refit", side_effect=failure):
            with self.assertRaisesRegex(ValueError, "unreliable solve"):
                backend.plan(*args, candidate=(1, 0, 3, 2))
        fits = [backend.refit(*args[:2], mask) for mask in ((0,), (1,), (0, 1, 2))]
        with patch.object(backend, "refit", side_effect=[*fits, failure]):
            result = backend.plan(*args, candidate=(1, 0, 3, 2))
        self.assertIn("candidate recheck at rank 3", result.fallback_reason)
        self.assertEqual(result.order, result.static_order)
        self.assertEqual(result.audit.sources, ("static",) * 5)
        self.assertEqual(result.audit.rechecked_ranks, (1, 3))
        self.assertEqual(result.audit.vetoed_ranks, (1, 3))


class StoredFitTests(unittest.TestCase):
    def test_fp32_reversal_restores_earlier_exports_and_all_other_ranks(self):
        # The first block has a robust gain at rank two. In the second block,
        # FP32 loses a 5/4 correction to 2**25, costing 16*(5/4)**2 = 25.
        W = [[1] * 6 + [2**25]]
        H = np.zeros((7, 7))
        H[:3, :3] = np.asarray(fixtures()["A"][1]) / 64
        H[3:, 3:] = ((4, 0, 5, 0), (0, 28, 0, 20), (5, 0, 9, 0), (0, 20, 0, 16))
        args = W, H, tuple((i,) for i in range(7)), range(8)
        candidate = tuple(range(7))
        full = backend.plan(*args, candidate=candidate)
        self.assertEqual(full.order, candidate)
        _close(full.losses[5], 26 / 64 + 38 / 9)
        cast = backend.plan(*args, candidate=candidate, export_dtype=np.float32)
        self.assertEqual(cast.audit.export_veto_rank, 5)
        self.assertIn("rank 5", cast.fallback_reason)
        self.assertGreater(*cast.audit.stored_comparisons[2])
        _close(cast.audit.stored_comparisons[5], (26 / 64 + 23, 26 / 64 + 38 / 9 + 25))
        self.assertEqual(cast.order, cast.static_order)
        self.assertEqual(cast.losses, cast.static_losses)
        self.assertEqual(cast.audit.sources, ("static",) * 8)
        self.assertEqual(cast.audit.stored_residuals[6], 20.)
        for r in range(8):
            direct = backend.refit(W, H, cast.static_order[:r])
            fit = cast.fits[r]
            self.assertEqual(fit.retained, direct.retained)
            self.assertEqual(fit.weights.dtype, np.float32)
            np.testing.assert_array_equal(fit.weights, direct.weights.astype(np.float32))

    def test_actual_storage_residual_and_damping_at_both_endpoints(self):
        delta = 2.**-26
        for dtype in (np.float32, np.float16):
            result = backend.plan(
                [[1 + delta]], [[3]], ((0,),), (0, 1), export_dtype=dtype, damping=1,
            )
            self.assertEqual(result.losses[0], 0.)
            self.assertEqual(result.fits[0].raw_loss, 3 * delta**2)
            self.assertEqual(result.fits[0].optimized_loss, 4 * delta**2)
            self.assertEqual(result.audit.stored_residuals, {0: 4 * delta, 1: 0.})
            self.assertEqual(result.fits[1].weights.shape, (1, 0))
            self.assertEqual(result.fits[1].weights.dtype, dtype)
        with self.assertRaises(ValueError):
            backend.plan([[1e40]], [[1]], ((0,),), (0,), export_dtype=np.float32)

    def test_successful_export_records_both_stored_objectives(self):
        result = backend.plan(*fixtures()["A"], (2,), export_dtype=np.float32)
        self.assertIsNone(result.audit.export_veto_rank)
        stored = float(np.float32(14 / 9))
        expected = 38 / 9 + 9 * (stored - 14 / 9)**2
        _close(result.audit.stored_comparisons[2], (23., expected))
        self.assertEqual(result.fits[2].weights[0, 0], stored)
        self.assertEqual(result.fits[2].optimized_loss, result.audit.stored_comparisons[2][1])
        self.assertGreater(result.audit.stored_residuals[2], 0.)
