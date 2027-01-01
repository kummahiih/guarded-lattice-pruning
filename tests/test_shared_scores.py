import unittest
from copy import deepcopy
from fractions import Fraction
from unittest.mock import patch

from guarded_lattice_pruning import sensitivity, shared_static_order, static_order


H_A = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
H_B = ((2, 1), (1, 2))
H_C = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))

W_DENSE = ((1, -1, 2, 0), (Fraction(1, 2), 1, Fraction(-1, 2), 0))
H_DENSE = ((2, 1, 1, 1), (1, 2, 1, 1), (1, 1, 2, 1), (1, 1, 1, 2))
PAIRS = ((2, 0), (3, 1))


class SharedScoreTests(unittest.TestCase):
    def assert_scores(self, W, H, groups, order, scores):
        result = shared_static_order(W, H, groups)
        self.assertEqual(result, (order, scores))
        self.assertEqual(result, static_order(W, H, groups))
        self.assertTrue(all(isinstance(x, Fraction) for x in result[1]))
        return result[1]

    def test_a_and_its_nine_group_extension_f(self):
        H_F = tuple(row + (0,) * 6 for row in H_A) + tuple(
            tuple(30 if i == j else 0 for j in range(9)) for i in range(3, 9)
        )
        for H in (H_A, H_F):
            with self.subTest(d=len(H)):
                groups = tuple((i,) for i in range(len(H)))
                order = (0, 2, 1) + tuple(range(3, len(H)))
                scores = (Fraction(11, 9), 3, Fraction(11, 4)) + (30,) * (len(H) - 3)
                self.assert_scores(((1,) * len(H),), H, groups, order, scores)

    def test_b_joint_deletion_and_label_ties(self):
        W = ((1, 1),)
        # Reversed coordinates ensure the original group label breaks the tie.
        scores = self.assert_scores(W, H_B, ((1,), (0,)), (0, 1), (Fraction(3, 2),) * 2)
        self.assertEqual(sum(scores), 3)
        self.assert_scores(W, H_B, ((1, 0),), (0,), (6,))

    def test_c_sign_changes_the_joint_score_only(self):
        for sign, joint in ((-1, 2), (1, 6)):
            with self.subTest(sign=sign):
                W = ((1, 1, sign, 1),)
                scores = (Fraction(2, 3), Fraction(12, 7), 2, 4)
                self.assert_scores(W, H_C, ((0,), (1,), (2,), (3,)), (0, 1, 2, 3), scores)
                self.assert_scores(W, H_C, PAIRS, (0, 1), (joint, 16))

    def test_e_scores_in_label_order(self):
        W = ((1, 1, -1, 1, 1),)
        H = (
            (6, 5, 2, 0, 0),
            (5, 16, 12, 0, 0),
            (2, 12, 16, 0, 0),
            (0, 0, 0, 24, 24),
            (0, 0, 0, 24, 32),
        )
        scores = (4, Fraction(112, 23), Fraction(448, 71), 6, 8)
        groups = tuple((i,) for i in range(5))
        self.assert_scores(W, H, groups, (0, 1, 3, 2, 4), scores)

    def test_rational_outputs_with_coupling_inside_and_across_pairs(self):
        inputs = [list(map(list, matrix)) for matrix in (W_DENSE, H_DENSE, PAIRS)]
        before = deepcopy(inputs)
        # Each pair conditioned on the other has diagonal 4/3 and cross term 1/3.
        self.assert_scores(*inputs, (1, 0), (Fraction(17, 2), Fraction(8, 3)))
        self.assertEqual(inputs, before)

    def test_zero_weight_regressor_and_tiny_positive_pivot(self):
        delta = Fraction(1, 2**60)
        H = ((1, 1), (1, 1 + delta))
        self.assert_scores(((0, 1),), H, ((0,), (1,)), (0, 1), (0, delta))

    def test_exact_gap_is_not_a_label_tie(self):
        delta = Fraction(1, 2**60)
        H = ((1 + delta, 0), (0, 1))
        self.assert_scores(((1, 1),), H, ((0,), (1,)), (1, 0), (1 + delta, 1))

    def test_one_moment_factor_and_separate_block_solves_without_refits(self):
        with (
            patch.object(sensitivity, "factor_spd", wraps=sensitivity.factor_spd) as factor,
            patch.object(sensitivity, "solve", wraps=sensitivity.solve) as solve,
            patch.object(sensitivity, "refit", wraps=sensitivity.refit) as direct,
        ):
            result = shared_static_order(W_DENSE, H_DENSE, PAIRS)
            direct.assert_not_called()
            self.assertEqual(result, static_order(W_DENSE, H_DENSE, PAIRS))
            self.assertEqual(direct.call_count, 2)

        matrices = [call.args[0] for call in factor.call_args_list]
        self.assertEqual(matrices[0], H_DENSE)
        self.assertEqual([len(matrix) for matrix in matrices], [4, 2, 2])
        factors = [call.args[0] for call in solve.call_args_list]
        self.assertCountEqual([len(lu) for lu in factors], [4] * 4 + [2] * 4)
        full = [lu for lu in factors if len(lu) == 4]
        self.assertTrue(all(lu is full[0] for lu in full))

    def test_one_group_needs_no_inverse(self):
        with (
            patch.object(sensitivity, "factor_spd", wraps=sensitivity.factor_spd) as factor,
            patch.object(sensitivity, "solve") as solve,
        ):
            inputs = W_DENSE, H_DENSE, ((2, 0, 3, 1),)
            self.assertEqual(shared_static_order(*inputs), static_order(*inputs))
            factor.assert_called_once()
            solve.assert_not_called()

    def test_invalid_partitions_and_coordinate_types(self):
        for groups in (
            (), ((),), ((0,), (1, 2, 3)), ((0, 1),), ((0, 2), (1, 2)), ((0, 1), (2, 4)),
        ):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                shared_static_order(W_DENSE, H_DENSE, groups)
        for invalid in (True, 1.0, Fraction(1)):
            with self.subTest(value=invalid), self.assertRaises(TypeError):
                shared_static_order(((1, 1),), H_B, ((0,), (invalid,)))

    def test_invalid_matrices_even_for_complete_deletion(self):
        for H in (((2, 1), (0, 2)), ((1, 1), (1, 1)), ((1, 2), (2, 1)), ((1,),)):
            with self.subTest(H=H), self.assertRaises(ValueError):
                shared_static_order(((1, 1),), H, ((0, 1),))
        for invalid in (True, 1.0):
            with self.subTest(value=invalid):
                with self.assertRaises(TypeError):
                    shared_static_order(((invalid,),), ((1,),), ((0,),))
                with self.assertRaises(TypeError):
                    shared_static_order(((1,),), ((invalid,),), ((0,),))
