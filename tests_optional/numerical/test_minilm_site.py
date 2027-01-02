"""GLP-25 fixture comparisons on teacher moments, without a model framework."""

import unittest
from unittest.mock import patch

import numpy as np

from guarded_lattice_pruning import numpy_backend as backend
from guarded_lattice_pruning._minilm_site import site_fit, site_fits
from guarded_lattice_pruning.evaluation import matched_budgets
from guarded_lattice_pruning.minilm_preflight import trial_plan


def _plan(d, size=7):
    return trial_plan()._replace(budgets=matched_budgets(d, alignment=1), window_size=size)


class SiteTests(unittest.TestCase):
    def test_batch_matches_single_widths_with_one_sweep_per_order(self):
        rng = np.random.default_rng(25)
        W = rng.normal(size=(3, 10)).astype(np.float32)
        train, held = rng.normal(size=(17, 10)), rng.normal(size=(6, 10))
        plan = _plan(10)
        args = W, train.T @ train / len(train), held.T @ held / len(held), plan
        widths = tuple(row.retained_width for row in plan.budgets.rows)
        for arm in plan.arms + ("greedy",):
            with self.subTest(arm=arm):
                with patch.object(backend, "sweep_losses", wraps=backend.sweep_losses) as sweeps:
                    fits = site_fits(*args, arm)
                self.assertEqual(tuple(fits), widths)
                self.assertLessEqual(sweeps.call_count, 2)
                if arm == "reversal":
                    # Rank seven is a common mask. Only the baseline fits it.
                    self.assertEqual(sweeps.call_args_list[0].args[4], (7,))
                    self.assertNotIn(7, sweeps.call_args_list[1].args[4])
                for width, fit in fits.items():
                    single = site_fit(*args, arm, width)
                    self.assertEqual(fit.retained, single.retained)
                    np.testing.assert_array_equal(fit.weights, single.weights)
                    self.assertFalse(fit.weights.flags.writeable)
                    self.assertEqual(fit[2:], single[2:])

    def test_raw_regressions_and_reachable_wins_on_a(self):
        plan = _plan(3)
        args = [[1, 1, 1]], [[4, 0, 5], [0, 3, 0], [5, 0, 9]], np.eye(3), plan
        self.assertEqual(site_fit(*args, "windows", 2).calibration_loss, 3.)
        self.assertLess(site_fit(*args, "static", 2).calibration_loss, 1.23)
        segment = site_fit(*args, "windows_segment", 1)
        guarded = site_fit(*args, "windows_two_pass", 1)
        self.assertEqual(segment.retained, (1,))
        self.assertEqual(segment.selection[:5], (2, 0, 1, 1, 0))
        self.assertIsNone(segment.selection.gain_per_accepted)
        self.assertEqual(guarded.retained, (2,))
        self.assertEqual(guarded.selection[:5], (2, 0, 1, 1, 1))
        self.assertEqual(guarded.selection.mean_gain, segment.selection.missed_gain / 4)
        self.assertEqual(site_fit(*args, "reversal", 1).retained, (0,))
        self.assertEqual(site_fit(*args, "reversal_two_pass", 1).selection[:5], (2, 0, 1, 0, 0))
        self.assertEqual(site_fit(*args, "greedy", 1).retained, (2,))

    def test_stored_losses_match_direct_validation_without_refitting(self):
        rng = np.random.default_rng(25)
        W = rng.normal(size=(8, 12)).astype(np.float32)
        train, held = rng.normal(size=(19, 12)), rng.normal(size=(5, 12))
        H, V = train.T @ train / len(train), held.T @ held / len(held)
        plan = _plan(12)
        for arm in plan.arms + ("greedy",):
            with self.subTest(arm=arm):
                result = site_fit(W, H, V, plan, arm, 6)
                ids = result.retained
                design = np.vstack((train, np.eye(12) * np.sqrt(len(train) * plan.damping)))
                solution = np.linalg.lstsq(design[:, ids], design @ W.T, rcond=None)[0].T
                np.testing.assert_array_equal(result.weights, solution.astype(np.float32))
                self.assertEqual(result.weights.dtype, np.float32)
                residual = W.astype(np.float64)
                residual[:, ids] -= result.weights
                for rows, loss in ((train, result.calibration_loss), (held, result.validation_loss)):
                    self.assertAlmostEqual(loss, np.sum((rows @ residual.T) ** 2) / len(rows))
                self.assertAlmostEqual(result.optimized_loss, result.calibration_loss
                                       + plan.damping * np.sum(residual ** 2))

    def test_reversal_restarts_at_each_window_including_the_short_tail(self):
        args = [range(1, 13)], np.eye(12), np.eye(12), _plan(12)
        self.assertEqual(site_fit(*args, "reversal", 11).retained,
                         tuple(i for i in range(12) if i != 6))
        self.assertEqual(site_fit(*args, "reversal", 5).retained, tuple(range(7, 12)))
        self.assertEqual(site_fit(*args, "reversal", 3).retained, (7, 8, 9))

    def test_a_rejected_cast_at_another_width_restores_the_whole_path(self):
        # The GLP-21 cast example. Remove the planned shift from the raw moment
        # so the shifted metric has exactly representable coefficients.
        H = np.zeros((7, 7))
        H[:3, :3] = np.asarray([[4, 0, 5], [0, 3, 0], [5, 0, 9]]) / 64
        H[3:, 3:] = ((4, 0, 5, 0), (0, 28, 0, 20), (5, 0, 9, 0), (0, 20, 0, 16))
        plan = _plan(7, 2)
        args = [[1] * 6 + [2**25]], H - plan.damping * np.eye(7), np.eye(7), plan
        for width in (2, 6):
            baseline = site_fit(*args, "static", width)
            result = site_fit(*args, "reversal_two_pass", width)
            self.assertEqual(result.export_veto_rank, 5)
            self.assertIn("stored gain", result.fallback_reason)
            self.assertEqual(result.selection.accepted_wins, 0)
            self.assertEqual(result.retained, baseline.retained)
            np.testing.assert_array_equal(result.weights, baseline.weights)
        self.assertGreater(site_fit(*args, "reversal", 2).optimized_loss,
                           site_fit(*args, "static", 2).optimized_loss)

    def test_uncertain_ties_and_window_fallbacks(self):
        args = [[1, 1, 1]], np.eye(3), np.eye(3), _plan(3)
        result = site_fit(*args, "reversal_two_pass", 2)
        self.assertEqual(result.selection[:5], (2, 2, 0, 0, 0))
        self.assertEqual(result.rechecked_ranks, (1, 2))
        for arm in ("windows", "windows_two_pass"):
            result = site_fit([[1, 0, 1]], *args[1:], arm, 2)
            self.assertEqual(result.window_fallbacks, ((0, "zero weight column"),))

    def test_reject_invalid_width_arm_moments_and_oversized_greedy(self):
        W, H, plan = [[1, 2, 3]], np.eye(3), _plan(3)
        for V, arm, width in ((H, "static", 1), (H.copy(), "static", 3),
                              (H.copy(), "static", True), (H.copy(), "unknown", 1),
                              (np.diag([-1, 2, 3]), "static", 1),
                              (np.full((3, 3), np.nan), "windows", 2)):
            with self.assertRaises(ValueError):
                site_fit(W, H, V, plan, arm, width)
        with self.assertRaisesRegex(ValueError, "64"):
            site_fit(None, None, None, trial_plan(), "greedy", 768)
