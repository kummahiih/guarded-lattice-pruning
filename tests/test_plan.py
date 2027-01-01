import unittest
from copy import deepcopy
from fractions import Fraction
from unittest.mock import patch

from guarded_lattice_pruning import plan, refit


W_A = ((1, 1, 1),)
H_A = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
GROUPS_A = ((0,), (1,), (2,))
W_B = ((1, 1),)
H_B = ((2, 1), (1, 2))
GROUPS_B = ((0,), (1,))


def _identity(n):
    return tuple(tuple(int(i == j) for j in range(n)) for i in range(n))


class PlanTests(unittest.TestCase):
    def test_fixture_a_sparse_request_still_guards_every_rank(self):
        result = plan(W_A, H_A, GROUPS_A, (2,))
        self.assertEqual(result.static_order, (0, 2, 1))
        self.assertEqual(result.candidate_order, (1, 0, 2))
        self.assertEqual(result.exposed_masks, ((), (1,), (0, 1, 2)))
        self.assertEqual(result.static_losses, (0, Fraction(11, 9), 23, 26))
        self.assertEqual(result.candidate_losses, (0, 3, Fraction(38, 9), 26))
        self.assertIsNone(result.fallback_reason)
        self.assertEqual(result.order, (0, 1, 2))
        self.assertEqual(result.losses, (0, Fraction(11, 9), Fraction(38, 9), 26))
        fit = ((2,), ((Fraction(14, 9),),), Fraction(38, 9))
        self.assertEqual(result.fits, {2: fit})
        _, rows, loss = result.fits[2]
        residual = 1 - rows[0][0]
        self.assertEqual(loss, 7 + 10 * residual + 9 * residual**2)

    def test_fixture_a_segment_veto_and_budget_independence(self):
        for guard in ("segment", "two_pass"):
            with self.subTest(guard=guard):
                sparse = plan(W_A, H_A, GROUPS_A, (2,), guard=guard)
                full = plan(W_A, H_A, GROUPS_A, range(4), guard=guard)
                self.assertEqual(set(full.fits), set(range(4)))
                self.assertEqual(full.order, sparse.order)
                self.assertEqual(full.losses, sparse.losses)
                self.assertEqual(full.fits[2], sparse.fits[2])
                if guard == "segment":
                    self.assertEqual(sparse.order, (0, 2, 1))
                    self.assertEqual(sparse.losses, sparse.static_losses)
                    self.assertEqual(sparse.fits, {2: ((1,), ((1,),), 23)})

    def test_fixture_c_output_direction_changes_the_winning_pair(self):
        H = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))
        groups = ((0,), (1,), (2,), (3,))
        baseline = (0, 1, 2, 3)
        flag = (0, 2, 1, 3)
        for guard in ("two_pass", "segment"):
            for sign, pair_loss, winner in ((-1, 2, flag), (1, 6, baseline)):
                with self.subTest(guard=guard, sign=sign):
                    result = plan(((1, 1, sign, 1),), H, groups, range(5), guard=guard)
                    self.assertEqual(result.static_order, baseline)
                    self.assertEqual(result.candidate_order, flag)
                    self.assertEqual(result.static_losses[2], Fraction(50, 21))
                    self.assertEqual(result.candidate_losses[2], pair_loss)
                    self.assertEqual(result.order, winner)
                    self.assertEqual(result.losses[2], min(pair_loss, Fraction(50, 21)))
                    previous = set()
                    for rank in range(5):
                        retained, _, loss = result.fits[rank]
                        deleted = set(range(4)) - set(retained)
                        self.assertEqual(deleted, set(winner[:rank]))
                        self.assertIn(deleted, (set(baseline[:rank]), set(flag[:rank])))
                        if rank:
                            self.assertLess(previous, deleted)
                        self.assertEqual(loss, result.losses[rank])
                        self.assertLessEqual(loss, result.static_losses[rank])
                        previous = deleted

    def test_fixture_b_static_only_never_calls_flag(self):
        with patch("guarded_lattice_pruning.planner.exact_flag") as flag:
            result = plan(W_B, H_B, GROUPS_B, (1,), candidate=None)
            flag.assert_not_called()
        self.assertIsNone(result.fallback_reason)
        self.assertIsNone(result.candidate_order)
        self.assertIsNone(result.candidate_losses)
        self.assertEqual(result.exposed_masks, ())
        self.assertEqual(result.order, (0, 1))
        self.assertEqual(result.losses, (0, Fraction(3, 2), 6))
        self.assertEqual(result.fits, {1: ((1,), ((Fraction(3, 2),),), Fraction(3, 2))})

    def test_nine_groups_fall_back_to_complete_static_curve(self):
        groups = tuple((i,) for i in range(9))
        result = plan(((1,) * 9,), _identity(9), groups, (8,))
        self.assertIn("eight", result.fallback_reason)
        self.assertIsNone(result.candidate_order)
        self.assertIsNone(result.candidate_losses)
        self.assertEqual(result.exposed_masks, ())
        self.assertEqual(result.order, tuple(range(9)))
        self.assertEqual(result.losses, tuple(range(10)))
        self.assertEqual(result.fits, {8: ((8,), ((1,),), 8)})

    def test_zero_column_inside_a_group_disables_only_the_flag(self):
        groups = ((0, 2), (1, 3))
        result = plan(((1, 2, 0, 4),), _identity(4), groups, (1,))
        self.assertIn("nonzero", result.fallback_reason)
        self.assertIsNone(result.candidate_order)
        self.assertEqual(result.order, result.static_order)
        self.assertEqual(result.losses, (0, 1, 21))
        self.assertEqual(result.fits, {1: ((1, 3), ((2, 4),), 1)})

    def test_zero_entries_in_different_outputs_do_not_disable_the_flag(self):
        W = ((1, 0), (0, Fraction(1, 2)))
        result = plan(W, _identity(2), GROUPS_B, ())
        self.assertIsNone(result.fallback_reason)
        self.assertEqual(result.candidate_order, (1, 0))
        self.assertEqual(result.losses, (0, Fraction(1, 4), Fraction(5, 4)))
        self.assertEqual(result.fits, {})

    def test_unrelated_flag_errors_propagate(self):
        with patch("guarded_lattice_pruning.planner.exact_flag") as flag:
            flag.side_effect = ValueError("bad hull")
            with self.assertRaisesRegex(ValueError, "bad hull"):
                plan(W_B, H_B, GROUPS_B, (1,))

    def test_fallback_does_not_hide_bad_moments_groups_or_weights(self):
        W = ((1, 0),)
        for H in (((1, 1), (1, 1)), ((1, 0), (1, 1))):
            with self.subTest(H=H), self.assertRaises(ValueError):
                plan(W, H, GROUPS_B, ())
        singular = _identity(9)[:8] + ((0,) * 9,)
        with self.assertRaisesRegex(ValueError, "positive definite"):
            plan(((1,) * 9,), singular, tuple((i,) for i in range(9)), (9,))
        with self.assertRaises(ValueError):
            plan(W, H_B, ((0,), (0,)), (1,))
        with self.assertRaises(TypeError):
            plan(((1, False),), H_B, GROUPS_B, (1,))

    def test_only_unique_requested_fits_are_reconstructed_and_inputs_preserved(self):
        inputs = ([[1, 1]], [[2, 1], [1, 2]], [[1], [0]], [2, 0, 2, 0])
        before = deepcopy(inputs)
        with patch("guarded_lattice_pruning.planner.refit", wraps=refit) as reconstruct:
            result = plan(*inputs)
        self.assertEqual(reconstruct.call_count, 2)
        self.assertEqual(result.fits, {0: ((0, 1), W_B, 0), 2: ((), ((),), 6)})
        self.assertEqual(inputs, before)
        with self.assertRaises(TypeError):
            result.fits[1] = result.fits[0]

    def test_budgets_are_validated_before_deduplication_or_fallback(self):
        W = ((1, 0),)
        for invalid in ("", bytes((1,)), {1: 2}):
            with self.subTest(budgets=invalid), self.assertRaises(TypeError):
                plan(W, H_B, GROUPS_B, invalid)
        for invalid in (True, 1.0, Fraction(1)):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                plan(W, H_B, GROUPS_B, (1, invalid))
        for invalid in (-1, 2):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                plan(W, H_B, ((0, 1),), (invalid,))

    def test_unknown_modes_are_rejected(self):
        for options in (
            {"candidate": "unknown"}, {"candidate": None, "guard": "unknown"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                plan(W_B, H_B, GROUPS_B, (1,), **options)
