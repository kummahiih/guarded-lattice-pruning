import unittest
from fractions import Fraction
from unittest.mock import Mock, patch

import guarded_lattice_pruning as glp
from guarded_lattice_pruning import planner


H_A = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
A = ((1, 1, 1),), H_A, ((0,), (1,), (2,))
H_F = tuple(row + (0,) * 6 for row in H_A) + tuple(
    tuple(30 if i == j else 0 for j in range(9)) for i in range(3, 9)
)
F = ((1,) * 9,), H_F, tuple((i,) for i in range(9))


class SuppliedOrderTests(unittest.TestCase):
    def test_fixture_f_both_guards_bypass_enumeration(self):
        tail = (3, 4, 5, 6, 7, 8)
        candidate = (1, 0, 2) + tail
        common = (26, 56, 86, 116, 146, 176, 206)
        with patch.object(planner, "exact_flag") as flag:
            two_pass = glp.plan(*F, (2,), candidate=candidate)
            segment = glp.plan(*F, (2,), candidate=candidate, guard="segment")
        flag.assert_not_called()
        for result in (two_pass, segment):
            self.assertEqual(result.static_order, (0, 2, 1) + tail)
            self.assertEqual(result.static_losses, (0, Fraction(11, 9), 23) + common)
            self.assertEqual(result.candidate_order, candidate)
            self.assertEqual(result.candidate_losses, (0, 3, Fraction(38, 9)) + common)
            self.assertEqual(result.exposed_masks, ())
            self.assertIsNone(result.fallback_reason)
        self.assertEqual(two_pass.order, (0, 1, 2) + tail)
        self.assertEqual(two_pass.losses, (0, Fraction(11, 9), Fraction(38, 9)) + common)
        self.assertEqual(two_pass.fits[2][2], Fraction(38, 9))
        self.assertEqual(segment.order, segment.static_order)
        self.assertEqual(segment.losses, segment.static_losses)
        self.assertEqual(segment.fits[2][2], 23)

    def test_fixture_f_default_still_falls_back_to_static(self):
        result = glp.plan(*F, (2,))
        self.assertIn("eight", result.fallback_reason)
        self.assertIsNone(result.candidate_order)
        self.assertIsNone(result.candidate_losses)
        self.assertEqual(result.order, result.static_order)
        self.assertEqual(result.losses[2], 23)

    def test_fixture_e_greedy_and_selected_curves(self):
        W = ((1, 1, -1, 1, 1),)
        H = (
            (6, 5, 2, 0, 0),
            (5, 16, 12, 0, 0),
            (2, 12, 16, 0, 0),
            (0, 0, 0, 24, 24),
            (0, 0, 0, 24, 32),
        )
        groups = tuple((i,) for i in range(5))
        greedy, raw = glp.greedy_order(W, H, groups)
        static = (0, 1, 3, 2, 4)
        baseline = (0, 4, Fraction(79, 4), Fraction(103, 4), 26, 124)
        self.assertEqual(raw, (0, 4, 10, Fraction(335, 16), 26, 124))
        for name, select in (
            ("two_pass", glp.two_pass_guard), ("segment", glp.segment_guard),
        ):
            with self.subTest(guard=name):
                expected = select(static, greedy, baseline, raw)
                result = glp.plan(W, H, groups, (), candidate=greedy, guard=name)
                self.assertEqual(result.candidate_order, greedy)
                self.assertEqual(result.candidate_losses, raw)
                self.assertEqual(result.order, expected)
                self.assertEqual(result.losses, glp.loss_curve(W, H, groups, expected))

    def test_copy_of_static_shares_one_sweep(self):
        candidate = [0, 2, 1]
        with patch.object(planner, "sweep_losses", wraps=glp.sweep_losses) as sweep:
            result = glp.plan(*A, (), candidate=candidate)
        sweep.assert_called_once()
        self.assertEqual(candidate, [0, 2, 1])
        candidate.clear()
        self.assertEqual(result.candidate_order, result.static_order)
        self.assertIs(result.candidate_losses, result.static_losses)
        self.assertIsNone(result.fallback_reason)
        self.assertEqual(result.exposed_masks, ())

    def test_snapshot_precedes_budget_iteration(self):
        candidate = [1, 0, 2]

        def budgets():
            candidate.clear()
            yield 2

        result = glp.plan(*A, budgets(), candidate=candidate)
        self.assertEqual(result.candidate_order, (1, 0, 2))
        self.assertEqual(result.fits[2][2], Fraction(38, 9))

    def test_grouped_order_keeps_a_zero_weight_regressor(self):
        W = ((1, 0, 1, 1),)
        H = ((2, 1, 0, 0), (1, 2, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
        groups = ((1, 3), (2, 0))
        result = glp.plan(W, H, groups, (1,), candidate=(1, 0))
        # Retaining column 1 to predict column 0 reduces the loss from 3 to 5/2.
        self.assertEqual(result.candidate_losses, (0, Fraction(5, 2), 4))
        self.assertEqual(result.losses, (0, 1, 4))
        self.assertIsNone(result.fallback_reason)
        self.assertEqual(result.exposed_masks, ())

    def test_invalid_orders_fail_before_scoring(self):
        with (
            patch.object(planner, "shared_static_order") as score,
            patch.object(planner, "exact_flag") as flag,
            patch.object(planner, "sweep_losses") as sweep,
        ):
            for invalid in ("greedy", (), (1, 0), (1, 1, 2), (-1, 0, 2), (1, 0, 3)):
                with self.subTest(candidate=invalid), self.assertRaises(ValueError):
                    glp.plan(*A, (), candidate=invalid)
            for invalid in (False, 0.0, Fraction(0), "0"):
                with self.subTest(label=invalid), self.assertRaises(TypeError):
                    glp.plan(*A, (), candidate=(invalid, 1, 2))
        score.assert_not_called()
        flag.assert_not_called()
        sweep.assert_not_called()

    def test_rejects_scores_and_callbacks(self):
        callback = Mock(return_value=(1, 0, 2))
        for invalid in (callback, ((1, 0, 2), (0, 3, 4, 26)), {0: 1, 1: 2, 2: 3}):
            with self.subTest(candidate=invalid), self.assertRaises(TypeError):
                glp.plan(*A, (), candidate=invalid)
        callback.assert_not_called()

    def test_fixture_d_compact_outputs_match_padded_refits(self):
        identity = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        rows = ((1, 0, 2),) * 2 + ((1, 0, 1), (1, 0, 0)) + ((0, 1, 0),) * 3
        for budget, padded in (
            (1, (0, 1, Fraction(14, 9))),
            (2, (0, 0, Fraction(14, 9))),
        ):
            with self.subTest(budget=budget):
                model, result = glp.compact_network(
                    identity, (0, 0, 0), ((1, 1, 1),), (5,), rows, budget,
                    candidate=[1, 0, 2],
                )
                self.assertEqual(result.candidate_order, (1, 0, 2))
                self.assertEqual(result.exposed_masks, ())
                self.assertEqual(len(model.producer_weights), 3 - budget)
                for row in rows + ((0, 0, 9), (-1, 2, -9)):
                    expected = 5 + sum(w * max(0, x) for w, x in zip(padded, row))
                    self.assertEqual(model(row), (expected,))
