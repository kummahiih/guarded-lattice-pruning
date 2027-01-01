import unittest
from copy import deepcopy
from fractions import Fraction
from unittest.mock import patch

from guarded_lattice_pruning import exact_flag, static_order


def _identity(n):
    return tuple(tuple(int(i == j) for j in range(n)) for i in range(n))


class FiltrationTests(unittest.TestCase):
    def test_fixture_a_rank_two_is_only_a_refinement(self):
        H = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
        order, exposed, minima = exact_flag(((1, 1, 1),), H, ((0,), (1,), (2,)))
        # The minimizing pair {0, 2} does not contain the winning singleton.
        self.assertEqual(minima, (1, 3, 11, 33))
        self.assertEqual(exposed, ((), (1,), (0, 1, 2)))
        self.assertEqual(order, (1, 0, 2))

    def test_fixture_c_exposes_every_rank_for_both_signs(self):
        H = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))
        groups = ((0,), (1,), (2,), (3,))
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                order, exposed, minima = exact_flag(((1, 1, sign, 1),), H, groups)
                self.assertEqual(order, (0, 2, 1, 3))
                self.assertEqual(exposed, ((), (0,), (0, 2), (0, 1, 2), (0, 1, 2, 3)))
                self.assertEqual(minima, (1, 1, 2, 6, 24))

    def test_eight_unit_columns_refine_by_label_with_only_endpoints(self):
        groups = tuple((i,) for i in reversed(range(8)))
        labels = tuple(range(8))
        result = exact_flag(((1,) * 8,), _identity(8), groups)
        self.assertEqual(result, (labels, ((), labels), (1,) * 9))

    def test_column_norms_change_the_first_label(self):
        result = exact_flag(((2, 1),), _identity(2), ((0,), (1,)))
        self.assertEqual(result, ((1, 0), ((), (1,), (0, 1)), (1, 1, 4)))

    def test_equal_ratios_refine_each_edge_by_group_label(self):
        groups = ((3,), (2,), (1,), (0,))
        order, exposed, minima = exact_flag(((2, 3, 2, 3),), _identity(4), groups)
        self.assertEqual(minima, (1, 4, 16, 144, 1296))
        self.assertEqual(exposed, ((), (1, 3), (0, 1, 2, 3)))
        self.assertEqual(order, (1, 3, 0, 2))

    def test_noncontiguous_groups_multiply_all_column_scales(self):
        result = exact_flag(((1, 2, 3, 4),), _identity(4), ((0, 2), (1, 3)))
        self.assertEqual(result, ((0, 1), ((), (0,), (0, 1)), (1, 9, 576)))

    def test_multi_output_fractional_gap_is_exact_and_preserves_inputs(self):
        inputs = ([[1, 0], [Fraction(1, 2**30), -1]], [[1, 0], [0, 1]], [[0], [1]])
        before = deepcopy(inputs)
        order, exposed, minima = exact_flag(*inputs)
        self.assertEqual(order, (1, 0))
        self.assertEqual(exposed, ((), (1,), (0, 1)))
        self.assertEqual(minima, (1, 1, 1 + Fraction(1, 2**60)))
        self.assertEqual(inputs, before)

    def test_one_new_rank_can_remove_multiple_vertices(self):
        H = ((1, 0, 1), (0, 2, 2), (1, 2, Fraction(13, 4)))
        order, exposed, minima = exact_flag(((1, 1, 1),), H, ((0,), (1,), (2,)))
        self.assertEqual(minima, (1, 1, 2, Fraction(1, 2)))
        self.assertEqual(exposed, ((), (0, 1, 2)))
        self.assertEqual(order, (0, 1, 2))

    def test_nine_groups_rejected_before_enumeration_only_for_flag(self):
        inputs = ((1,) * 9,), _identity(9), tuple((i,) for i in range(9))
        with patch("guarded_lattice_pruning.filtration.combinations") as subsets:
            with self.assertRaisesRegex(ValueError, "eight"):
                exact_flag(*inputs)
            subsets.assert_not_called()
        self.assertEqual(static_order(*inputs), (tuple(range(9)), (1,) * 9))

    def test_zero_column_inside_group_rejected_only_for_flag(self):
        inputs = ((1, 0), (2, 0)), _identity(2), ((0, 1),)
        with self.assertRaisesRegex(ValueError, "nonzero"):
            exact_flag(*inputs)
        self.assertEqual(static_order(*inputs), ((0,), (5,)))

    def test_rejects_invalid_partitions_and_inexact_ids(self):
        for groups in ((), ((0,), (0,)), ((0, 1), (2, 4)), ((0,), (1, 2, 3))):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                exact_flag(((1, 1, 1, 1),), _identity(4), groups)
        with self.assertRaises(TypeError):
            exact_flag(((1, 1),), _identity(2), ((0,), (True,)))

    def test_requires_exact_compatible_matrices(self):
        for W, H, error in (
            (((1,),), _identity(2), ValueError),
            (((1, True),), _identity(2), TypeError),
            (((1, 1),), ((1, 0), (0, 1.0)), TypeError),
        ):
            with self.subTest(W=W, H=H), self.assertRaises(error):
                exact_flag(W, H, ((0,), (1,)))

    def test_full_moment_must_be_symmetric_positive_definite(self):
        for H in (((2, 1), (0, 2)), ((1, 1), (1, 1)), ((1, 2), (2, 1))):
            with self.subTest(H=H), self.assertRaises(ValueError):
                exact_flag(((1, 1),), H, ((0,), (1,)))
