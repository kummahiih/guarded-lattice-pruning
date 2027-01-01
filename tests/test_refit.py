import unittest
from copy import deepcopy
from fractions import Fraction

from guarded_lattice_pruning import refit


W_B = ((1, 1),)
H_B = ((2, 1), (1, 2))


class RefitTests(unittest.TestCase):
    def test_fixture_b_single_deletion(self):
        expected = Fraction(3, 2)
        self.assertEqual(refit(W_B, H_B, (0,)), ((1,), ((expected,),), expected))

    def test_fixture_b_empty_and_full_masks(self):
        self.assertEqual(refit(W_B, H_B, ()), ((0, 1), W_B, 0))
        self.assertEqual(refit(W_B, H_B, (1, 0)), ((), ((),), 6))

    def test_fixture_a_coefficient_and_residual(self):
        H = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
        retained, rows, loss = refit(((1, 1, 1),), H, (0, 1))
        self.assertEqual(retained, (2,))
        self.assertEqual(rows, ((Fraction(14, 9),),))
        self.assertEqual(loss, Fraction(38, 9))
        # The zero-padded residual is (1, 1, r).
        r = 1 - rows[0][0]
        self.assertEqual(loss, 4 + 3 + 10 * r + 9 * r * r)

    def test_zero_weight_regressor_is_available(self):
        result = refit(((1, 0),), H_B, (0,))
        self.assertEqual(result, ((1,), ((Fraction(1, 2),),), Fraction(3, 2)))

    def test_stacked_outputs_sum_losses_and_preserve_row_count(self):
        weights = W_B * 2
        expected = ((Fraction(3, 2),),) * 2
        self.assertEqual(refit(weights, H_B, (0,)), ((1,), expected, 3))
        self.assertEqual(refit(weights, H_B, (0, 1)), ((), ((), ()), 12))

    def test_coupled_retained_columns_and_distinct_outputs(self):
        weights = [[1, 1, 0], [0, -2, 1]]
        moment = [[2, 1, 1], [1, 3, 0], [1, 0, 2]]
        inputs = weights, moment, [1]
        before = deepcopy(inputs)
        # Projecting column 1 onto (0, 2) gives (2/3, -1/3) with loss 7/3.
        rows = (
            (Fraction(5, 3), Fraction(-1, 3)),
            (Fraction(-4, 3), Fraction(5, 3)),
        )
        self.assertEqual(refit(*inputs), ((0, 2), rows, Fraction(35, 3)))
        self.assertEqual(inputs, before)

    def test_small_positive_pivot_and_fractional_weights(self):
        delta = Fraction(1, 2**60)
        H = ((1, 1), (1, 1 + delta))
        half = Fraction(1, 2)
        result = refit(((0, half),), H, (1,))
        self.assertEqual(result, ((0,), ((half,),), delta / 4))

    def test_malformed_dimensions(self):
        for W, H in (
            ((), H_B), (((),), ()), (((1,),), H_B), (((1, 1), (1,)), H_B),
            (W_B, ()), (W_B, ((2, 1),)), (W_B, ((2, 1), (1,))),
            (W_B, ((2, 1, 0), (1, 2, 0))),
        ):
            with self.subTest(W=W, H=H), self.assertRaises(ValueError):
                refit(W, H, ())

    def test_matrices_require_ordered_rows(self):
        for invalid in ((1, 1), ({0: 1, 1: 1},), {(1, 1)}):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                refit(invalid, H_B, ())

    def test_rejects_inexact_entries_even_in_deleted_coordinates(self):
        for invalid in (True, 1.0, "1"):
            with self.subTest(value=invalid):
                with self.assertRaises(TypeError):
                    refit(((invalid, 1),), H_B, (0,))
                with self.assertRaises(TypeError):
                    refit(W_B, ((invalid, 1), (1, 2)), (0,))

    def test_deleted_ids_must_be_distinct_and_in_range(self):
        for deleted in ((0, 0), (-1,), (2,), (2**100,)):
            with self.subTest(deleted=deleted), self.assertRaises(ValueError):
                refit(W_B, H_B, deleted)

    def test_deleted_ids_must_be_integers(self):
        for invalid in (False, 1.0, Fraction(1)):
            with self.subTest(value=invalid), self.assertRaises(TypeError):
                refit(W_B, H_B, (invalid,))

    def test_validate_full_moment_for_every_mask_size(self):
        for H in (
            ((2, 1), (0, 2)),  # asymmetric
            ((1, 1), (1, 1)),  # singular
            ((1, 2), (2, 1)),  # indefinite despite positive diagonal
        ):
            for deleted in ((), (1,), (0, 1)):
                with self.subTest(H=H, deleted=deleted), self.assertRaises(ValueError):
                    refit(W_B, H, deleted)
