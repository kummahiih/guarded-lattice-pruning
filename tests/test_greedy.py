import unittest
from copy import deepcopy
from fractions import Fraction
from unittest.mock import patch

from guarded_lattice_pruning import (
    greedy_order, loss_curve, plan, refit, segment_guard, static_order, two_pass_guard,
)


W_E = ((1, 1, -1, 1, 1),)
H_E = (
    (6, 5, 2, 0, 0),
    (5, 16, 12, 0, 0),
    (2, 12, 16, 0, 0),
    (0, 0, 0, 24, 24),
    (0, 0, 0, 24, 32),
)
GROUPS_E = ((0,), (1,), (2,), (3,), (4,))


class GreedyTests(unittest.TestCase):
    def test_fixture_a_recomputes_after_the_first_deletion(self):
        H = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
        result = greedy_order(((1, 1, 1),), H, ((0,), (1,), (2,)))
        self.assertEqual(result, ((0, 1, 2), (0, Fraction(11, 9), Fraction(38, 9), 26)))

    def test_fixture_c_sign_changes_the_second_deletion(self):
        H = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))
        groups = ((0,), (1,), (2,), (3,))
        first = Fraction(2, 3)
        for sign, order, losses in (
            (-1, (0, 2, 1, 3), (0, first, 2, Fraction(26, 7), 18)),
            (1, (0, 1, 2, 3), (0, first, Fraction(50, 21), Fraction(54, 7), 22)),
        ):
            with self.subTest(sign=sign):
                W = ((1, 1, sign, 1),)
                self.assertEqual(greedy_order(W, H, groups), (order, losses))
                self.assertEqual(loss_curve(W, H, groups, order), losses)

    def test_fixture_e_refits_each_extension_once_on_the_original_layer(self):
        # Total losses by remaining label for each successive greedy prefix.
        choices = (
            {0: 4, 1: Fraction(112, 23), 2: Fraction(448, 71), 3: 6, 4: 8},
            {1: Fraction(79, 4), 2: Fraction(239, 16), 3: 10, 4: 12},
            {1: Fraction(103, 4), 2: Fraction(335, 16), 4: 108},
            {1: 26, 4: Fraction(1903, 16)},
            {4: 124},
        )
        with patch("guarded_lattice_pruning.sensitivity.refit", wraps=refit) as direct:
            order, losses = greedy_order(W_E, H_E, GROUPS_E)

        expected_masks = []
        for rank, row in enumerate(choices):
            prefix = set(order[:rank])
            self.assertEqual(row.keys(), set(range(5)) - prefix)
            winner = min(row, key=lambda label: (row[label], label))
            self.assertEqual(order[rank], winner)
            self.assertEqual(losses[rank + 1], row[winner])
            for label, expected in row.items():
                mask = prefix | {label}
                self.assertEqual(refit(W_E, H_E, mask)[2], expected)
                expected_masks.append(mask)

        actual_masks = []
        for call in direct.call_args_list:
            self.assertEqual(call.args[:2], (W_E, H_E))
            actual_masks.append(set(call.args[2]))
        self.assertCountEqual(actual_masks, expected_masks)
        self.assertEqual(losses, loss_curve(W_E, H_E, GROUPS_E, order))

    def test_fixture_e_greedy_and_lattice_curves_cross(self):
        order, losses = greedy_order(W_E, H_E, GROUPS_E)
        self.assertEqual(order, (0, 3, 2, 1, 4))
        self.assertEqual(losses, (0, 4, 10, Fraction(335, 16), 26, 124))
        lattice = plan(W_E, H_E, GROUPS_E, ())
        self.assertEqual(lattice.candidate_order, (0, 1, 2, 3, 4))
        self.assertEqual(lattice.candidate_losses, (0, 4, Fraction(79, 4), 20, 26, 124))
        self.assertLess(losses[2], lattice.candidate_losses[2])
        self.assertGreater(losses[3], lattice.candidate_losses[3])

    def test_identity_ties_use_original_group_ids_above_eight_groups(self):
        H = tuple(tuple(int(i == j) for j in range(9)) for i in range(9))
        groups = tuple((i,) for i in reversed(range(9)))
        result = greedy_order(((1,) * 9,), H, groups)
        self.assertEqual(result, (tuple(range(9)), tuple(range(10))))

    def test_small_exact_gap_across_outputs_is_not_a_tie(self):
        W = ((1, 1), (Fraction(1, 2**30), 0))
        result = greedy_order(W, ((1, 0), (0, 1)), ((0,), (1,)))
        self.assertEqual(result, ((1, 0), (0, 1, 2 + Fraction(1, 2**60))))

    def test_noncontiguous_groups_keep_zero_regressor_and_preserve_inputs(self):
        W = [[1, 0, 1, 2]]
        H = [[2, 1, 0, 0], [1, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        groups = [[1, 3], [2, 0]]
        before = deepcopy((W, H, groups))
        # Retaining column 1 lets it predict column 0, reducing loss from 3 to 5/2.
        self.assertEqual(greedy_order(W, H, groups), ((1, 0), (0, Fraction(5, 2), 7)))
        self.assertEqual((W, H, groups), before)

    def test_invalid_partition_or_layer(self):
        with self.assertRaises(ValueError):
            greedy_order(W_E, H_E, ((0,), (1,), (2,), (3,), (3,)))
        with self.assertRaises(ValueError):
            greedy_order(((1, 1),), ((1, 1), (1, 1)), ((0, 1),))
        for invalid in (False, 1.0):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                greedy_order(((invalid,),), ((1,),), ((0,),))

    def test_both_guards_compare_greedy_with_static_at_every_rank(self):
        # Replace E's last block by one independent coordinate. The greedy
        # pair now cannot reach the only safe triple, so both guards veto it.
        H_four = tuple(row[:4] for row in H_E[:3]) + ((0, 0, 0, 7),)
        for W, H, groups, expected in (
            (W_E, H_E, GROUPS_E, (0, 3, 2, 1, 4)),
            (((1, 1, -1, 1),), H_four, GROUPS_E[:4], (0, 1, 2, 3)),
        ):
            static, _ = static_order(W, H, groups)
            baseline = loss_curve(W, H, groups, static)
            greedy, losses = greedy_order(W, H, groups)
            for guard in (segment_guard, two_pass_guard):
                with self.subTest(guard=guard.__name__, n=len(groups)):
                    order = guard(static, greedy, baseline, losses)
                    self.assertEqual(order, expected)
                    previous = set()
                    for rank, loss in enumerate(loss_curve(W, H, groups, order)):
                        mask = set(order[:rank])
                        self.assertIn(mask, (set(static[:rank]), set(greedy[:rank])))
                        if rank:
                            self.assertLess(previous, mask)
                        self.assertLessEqual(loss, baseline[rank])
                        previous = mask
