import unittest
from copy import deepcopy
from fractions import Fraction

from guarded_lattice_pruning import loss_curve, static_order


W_A = ((1, 1, 1),)
H_A = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
GROUPS_A = ((0,), (1,), (2,))
W_B = ((1, 1),)
H_B = ((2, 1), (1, 2))
W_FOUR = ((1, 2, 3, 4),)
IDENTITY = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
PAIRS = ((0, 2), (1, 3))


class SensitivityTests(unittest.TestCase):
    def test_fixture_a_scores_stay_in_label_order(self):
        order, scores = static_order(W_A, H_A, GROUPS_A)
        self.assertEqual(order, (0, 2, 1))
        self.assertEqual(scores, (Fraction(11, 9), 3, Fraction(11, 4)))

    def test_fixture_a_refits_every_prefix_of_each_supplied_order(self):
        for order, expected in (
            ((0, 2, 1), (0, Fraction(11, 9), 23, 26)),
            ((1, 0, 2), (0, 3, Fraction(38, 9), 26)),
            ((0, 1, 2), (0, Fraction(11, 9), Fraction(38, 9), 26)),
        ):
            with self.subTest(order=order):
                self.assertEqual(loss_curve(W_A, H_A, GROUPS_A, order), expected)

    def test_fixture_b_joint_score_and_tied_singletons(self):
        self.assertEqual(static_order(W_B, H_B, ((0, 1),)), ((0,), (6,)))
        self.assertEqual(loss_curve(W_B, H_B, ((0, 1),), (0,)), (0, 6))
        # Reverse coordinate IDs so the tie must be broken by group label.
        order, scores = static_order(W_B, H_B, ((1,), (0,)))
        self.assertEqual(order, (0, 1))
        self.assertEqual(scores, (Fraction(3, 2),) * 2)
        self.assertEqual(sum(scores), 3)

    def test_noncontiguous_groups_are_deleted_together(self):
        order, scores = static_order(W_FOUR, IDENTITY, PAIRS)
        self.assertEqual((order, scores), ((0, 1), (10, 20)))
        self.assertEqual(loss_curve(W_FOUR, IDENTITY, PAIRS, order), (0, 10, 30))
        self.assertEqual(loss_curve(W_FOUR, IDENTITY, PAIRS, (1, 0)), (0, 20, 30))

    def test_fixture_c_sign_changes_pair_loss_but_not_static_scores(self):
        H = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))
        groups = ((0,), (1,), (2,), (3,))
        for sign, pair_loss in ((-1, 2), (1, 6)):
            with self.subTest(sign=sign):
                W = ((1, 1, sign, 1),)
                order, scores = static_order(W, H, groups)
                self.assertEqual(order, (0, 1, 2, 3))
                self.assertEqual(scores, (Fraction(2, 3), Fraction(12, 7), 2, 4))
                self.assertEqual(loss_curve(W, H, groups, order)[2], Fraction(50, 21))
                self.assertEqual(loss_curve(W, H, groups, (0, 2, 1, 3))[2], pair_loss)

    def test_zero_weight_regressor_and_multiple_outputs_preserve_inputs(self):
        inputs = ([[1, 0], [1, 0]], [[2, 1], [1, 2]], [[1], [0]], [1, 0])
        before = deepcopy(inputs)
        self.assertEqual(static_order(*inputs[:3]), ((0, 1), (0, 3)))
        self.assertEqual(loss_curve(*inputs), (0, 3, 4))
        self.assertEqual(inputs, before)

    def test_exact_ranking_beyond_eight_groups(self):
        delta = Fraction(1, 2**60)
        diagonal = (1 + delta,) + (1,) * 8
        H = tuple(
            tuple(x if i == j else 0 for j in range(9))
            for i, x in enumerate(diagonal)
        )
        W = ((1,) * 9,)
        groups = tuple((i,) for i in range(9))
        order, scores = static_order(W, H, groups)
        self.assertEqual(scores, diagonal)
        self.assertEqual(order, (1, 2, 3, 4, 5, 6, 7, 8, 0))
        expected = tuple(range(9)) + (9 + delta,)
        self.assertEqual(loss_curve(W, H, groups, order), expected)

    def test_invalid_partitions(self):
        for groups in (
            (), ((),), ((0,), (1, 2, 3)), ((0, 2),),
            ((0, 0), (1, 3)), ((0, 2), (2, 3)),
            ((-1, 2), (1, 3)), ((0, 2), (1, 4)),
        ):
            with self.subTest(groups=groups):
                with self.assertRaises(ValueError):
                    static_order(W_FOUR, IDENTITY, groups)
                with self.assertRaises(ValueError):
                    loss_curve(W_FOUR, IDENTITY, groups, tuple(range(len(groups))))

    def test_order_must_permute_group_labels(self):
        for order in ((), (0,), (0, 0), (-1, 1), (0, 2), (0, 1, 2, 3)):
            with self.subTest(order=order), self.assertRaises(ValueError):
                loss_curve(W_FOUR, IDENTITY, PAIRS, order)

    def test_coordinate_and_group_ids_require_integers(self):
        for invalid in (True, 1.0, Fraction(1)):
            with self.subTest(invalid=invalid):
                with self.assertRaises(TypeError):
                    static_order(W_B, H_B, ((0,), (invalid,)))
                with self.assertRaises(TypeError):
                    loss_curve(W_B, H_B, ((0,), (1,)), (0, invalid))

    def test_groups_and_order_require_sequences_of_ids(self):
        for groups in ({(0,), (1,)}, (0, 1), ({0}, (1,)), (bytes((0, 1)),)):
            with self.subTest(groups=groups), self.assertRaises(TypeError):
                static_order(W_B, H_B, groups)
        for order in ({0, 1}, {0: 1, 1: 0}, bytes((0, 1))):
            with self.subTest(order=order), self.assertRaises(TypeError):
                loss_curve(W_B, H_B, ((0,), (1,)), order)

    def test_full_moment_and_exact_weights_required_for_joint_deletion(self):
        for W, H, error in (
            (W_B, ((1, 1), (1, 1)), ValueError),
            (((1, False),), H_B, TypeError),
            (W_B, ((2, 1), (1, 2.0)), TypeError),
        ):
            with self.subTest(W=W, H=H):
                with self.assertRaises(error):
                    static_order(W, H, ((0, 1),))
                with self.assertRaises(error):
                    loss_curve(W, H, ((0, 1),), (0,))
