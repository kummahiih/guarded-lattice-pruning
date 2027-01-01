import unittest
from fractions import Fraction

from guarded_lattice_pruning.guards import segment_guard


class SegmentGuardTests(unittest.TestCase):
    def test_fixture_a_later_win_cannot_rescue_segment(self):
        order = segment_guard(
            (0, 2, 1), (1, 0, 2),
            (0, Fraction(11, 9), 23, 26), (0, 3, Fraction(38, 9), 26),
        )
        self.assertEqual(order, (0, 2, 1))

    def test_equal_prefix_sets_allow_switch_at_rank_two(self):
        order = segment_guard(
            (0, 1, 2, 3), (1, 0, 3, 2),
            (0, 2, 4, 6, 8), (0, 1, 4, 7, 8),
        )
        self.assertEqual(order, (1, 0, 2, 3))

    def test_late_loss_rejects_only_its_own_segment(self):
        # Both orders add label 1 at rank two, but their sets still differ.
        order = segment_guard(
            (0, 1, 2, 3, 4), (2, 1, 0, 4, 3),
            (0, 2, 3, 4, 6, 8), (0, 1, 4, 4, 5, 8),
        )
        self.assertEqual(order, (0, 1, 2, 4, 3))

    def test_ties_on_distinct_masks_choose_candidate_without_mutating_inputs(self):
        inputs = ([0, 1, 2], [2, 0, 1], [0, 1, 2, 3], [0, 1, 2, 3])
        before = tuple(values.copy() for values in inputs)
        self.assertEqual(segment_guard(*inputs), (2, 0, 1))
        self.assertEqual(inputs, before)

    def test_exact_difference_is_not_a_tie(self):
        higher = 1 + Fraction(1, 2**60)
        order = segment_guard((0, 1), (1, 0), (0, 1, 2), (0, higher, 2))
        self.assertEqual(order, (0, 1))

    def test_identical_masks(self):
        order = (2, 0, 1)
        losses = (0, Fraction(1, 2), 1, 3)
        self.assertEqual(segment_guard(order, order, losses, losses), order)

    def test_empty_and_singleton(self):
        self.assertEqual(segment_guard((), (), (0,), (0,)), ())
        self.assertEqual(segment_guard((0,), (0,), (0, 2), (0, 2)), (0,))

    def test_invalid_permutations(self):
        for invalid in ((0, 0), (0, 2), (-1, 0), (0,), (0, 1, 2)):
            for orders in ((invalid, (0, 1)), ((0, 1), invalid)):
                with self.subTest(orders=orders), self.assertRaisesRegex(
                    ValueError, "permutation"
                ):
                    segment_guard(*orders, (0, 1, 2), (0, 1, 2))

    def test_labels_must_be_integers(self):
        for label in (True, 1.0, Fraction(1)):
            with self.subTest(label=label), self.assertRaises(TypeError):
                segment_guard((0, 1), (label, 0), (0, 1, 2), (0, 1, 2))

    def test_orders_and_curves_must_be_sequences(self):
        with self.assertRaises(TypeError):
            segment_guard({0, 1}, (1, 0), (0, 1, 2), (0, 1, 2))
        # Iterating a mapping would validate its keys instead of its losses.
        with self.assertRaises(TypeError):
            segment_guard((0, 1), (1, 0), (0, 1, 2), {0: 0, 1: 1.0, 2: 2})

    def test_missing_or_extra_ranks(self):
        for invalid in ((), (1, 2), (0, 1), (0, 1, 2, 3)):
            for curves in ((invalid, (0, 1, 2)), ((0, 1, 2), invalid)):
                with self.subTest(curves=curves), self.assertRaises(ValueError):
                    segment_guard((0, 1), (1, 0), *curves)
        with self.assertRaises(ValueError):
            segment_guard((), (), (), ())

    def test_losses_start_at_zero_and_are_nonnegative(self):
        with self.assertRaises(ValueError):
            segment_guard((0,), (0,), (1, 2), (1, 2))
        with self.assertRaises(ValueError):
            segment_guard((0, 1), (1, 0), (0, -1, 2), (0, 1, 2))

    def test_nonexact_losses_are_rejected_even_at_endpoints(self):
        for curve in ((False, 1, 2), (0, True, 2), (0, 1.0, 2), (0, 1, 2.0)):
            with self.subTest(curve=curve), self.assertRaises(TypeError):
                segment_guard((0, 1), (1, 0), (0, 1, 2), curve)

    def test_conflicting_losses_at_intermediate_and_final_cuts(self):
        for rank, curve in ((2, (0, 3, 5, 6, 8)), (4, (0, 3, 4, 6, 9))):
            with self.subTest(rank=rank), self.assertRaisesRegex(
                ValueError, f"rank {rank}"
            ):
                segment_guard((0, 1, 2, 3), (1, 0, 3, 2), (0, 2, 4, 6, 8), curve)
