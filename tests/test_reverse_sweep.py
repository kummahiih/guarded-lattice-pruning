import unittest
from copy import deepcopy
from fractions import Fraction
from itertools import permutations
from unittest.mock import patch

from guarded_lattice_pruning import loss_curve, sensitivity, sweep_losses


W_A = ((1, 1, 1),)
H_A = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
GROUPS_A = ((0,), (1,), (2,))
H_C = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))


class ReverseSweepTests(unittest.TestCase):
    def assert_matches_direct(self, W, H, groups, orders):
        for order in orders:
            with self.subTest(W=W, order=order):
                expected = loss_curve(W, H, groups, order)
                self.assertEqual(sweep_losses(W, H, groups, order), expected)

    def test_every_singleton_order_in_a_and_both_signs_of_c(self):
        self.assert_matches_direct(W_A, H_A, GROUPS_A, permutations(range(3)))
        groups = ((0,), (1,), (2,), (3,))
        for sign in (-1, 1):
            W = ((1, 1, sign, 1),)
            self.assert_matches_direct(W, H_C, groups, permutations(range(4)))

    def test_fixture_c_only_records_whole_group_boundaries(self):
        groups = ((0, 2), (1, 3))
        for sign, first, full in ((-1, 2, 18), (1, 6, 22)):
            W = ((1, 1, sign, 1),)
            for order, loss in (((0, 1), first), ((1, 0), 16)):
                with self.subTest(sign=sign, order=order):
                    losses = sweep_losses(W, H_C, groups, order)
                    self.assertEqual(losses, (0, loss, full))
                    self.assertEqual(losses, loss_curve(W, H_C, groups, order))

    def test_fixture_e_static_greedy_and_flag_orders(self):
        W = ((1, 1, -1, 1, 1),)
        H = (
            (6, 5, 2, 0, 0),
            (5, 16, 12, 0, 0),
            (2, 12, 16, 0, 0),
            (0, 0, 0, 24, 24),
            (0, 0, 0, 24, 32),
        )
        groups = ((0,), (1,), (2,), (3,), (4,))
        orders = ((0, 1, 3, 2, 4), (0, 3, 2, 1, 4), (0, 1, 2, 3, 4))
        self.assert_matches_direct(W, H, groups, orders)

    def test_multiple_outputs_keep_zero_weight_regressors(self):
        W = ((1, 0, 0, 0), (Fraction(1, 2), 1, 0, 0))
        groups = ((3, 2), (1, 0))
        losses = sweep_losses(W, H_C, groups, (1, 0))
        # Conditioning on columns 2 and 3 gives (5/4)(2/3) + 12/7.
        self.assertEqual(losses, (0, Fraction(107, 42), Fraction(17, 4)))
        self.assertEqual(losses, loss_curve(W, H_C, groups, (1, 0)))

    def test_one_descending_pass_without_refits(self):
        inputs = W_A, H_A, GROUPS_A, (1, 0, 2)
        with (
            patch.object(
                sensitivity, "_eliminate_last", wraps=sensitivity._eliminate_last
            ) as step,
            patch.object(sensitivity, "refit", wraps=sensitivity.refit) as direct,
        ):
            losses = sweep_losses(*inputs)
            direct.assert_not_called()
            self.assertEqual(losses, loss_curve(*inputs))
            self.assertEqual(direct.call_count, 4)

        calls = step.call_args_list
        self.assertEqual([call.args[1] for call in calls], [2, 1, 0])
        for call in calls[1:]:
            self.assertIs(call.args[0], calls[0].args[0])

    def test_tiny_positive_final_pivot_and_mutable_inputs(self):
        delta = Fraction(1, 2**60)
        inputs = [[0, Fraction(1, 2)]], [[1, 1], [1, 1 + delta]], [[0], [1]], [1, 0]
        before = deepcopy(inputs)
        losses = sweep_losses(*inputs)
        self.assertEqual(losses, (0, delta / 4, (1 + delta) / 4))
        self.assertTrue(all(isinstance(loss, Fraction) for loss in losses))
        self.assertEqual(inputs, before)

    def test_supplied_order_above_eight_groups(self):
        H = tuple(tuple(int(i == j) for j in range(9)) for i in range(9))
        groups = tuple((i,) for i in range(9))
        losses = sweep_losses(((1,) * 9,), H, groups, tuple(reversed(range(9))))
        self.assertEqual(losses, tuple(range(10)))

    def test_invalid_orders_and_partitions(self):
        for order in ((0, 1), (0, 0, 2), (0, 1, 3), (-1, 0, 1)):
            with self.subTest(order=order), self.assertRaises(ValueError):
                sweep_losses(W_A, H_A, GROUPS_A, order)
        for groups in ((), ((0,), (1, 2)), ((0,), (1,), (1,)), ((0,), (1,))):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                sweep_losses(W_A, H_A, groups, tuple(range(len(groups))))

    def test_exact_matrices_and_integer_ids_required(self):
        for invalid in (True, 1.0):
            with self.subTest(value=invalid):
                with self.assertRaises(TypeError):
                    sweep_losses(((invalid,),), ((1,),), ((0,),), (0,))
                with self.assertRaises(TypeError):
                    sweep_losses(((1,),), ((invalid,),), ((0,),), (0,))
        for invalid in (True, 1.0, Fraction(1)):
            with self.subTest(label=invalid), self.assertRaises(TypeError):
                sweep_losses(W_A, H_A, GROUPS_A, (0, invalid, 2))
            with self.subTest(coordinate=invalid), self.assertRaises(TypeError):
                sweep_losses(W_A, H_A, ((0,), (invalid,), (2,)), (0, 1, 2))

    def test_moment_must_match_weights_and_be_symmetric(self):
        with self.assertRaises(ValueError):
            sweep_losses(((1,),), H_A, GROUPS_A, (0, 1, 2))
        with self.assertRaises(ValueError):
            sweep_losses(((1, 1),), ((2, 1), (0, 2)), ((0, 1),), (0,))

    def test_every_pivot_must_be_positive_even_with_one_group(self):
        for H in (
            ((1, 0), (0, 0)),  # first pivot
            ((1, 0, 0), (0, 1, 1), (0, 1, 1)),  # interior pivot
            ((1, 1), (1, 1)),  # zero final pivot
            ((1, 2), (2, 1)),  # negative final pivot
        ):
            with self.subTest(H=H), self.assertRaisesRegex(ValueError, "positive definite"):
                sweep_losses(((1,) * len(H),), H, (tuple(range(len(H))),), (0,))
