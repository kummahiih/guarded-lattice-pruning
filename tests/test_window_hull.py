import math
import unittest
from fractions import Fraction

from guarded_lattice_pruning._window_hull import local_masks, refine_window


TOL = 1e-12


def summary(*rows):
    """Convert exact determinant ratios to compact log costs, with no failures."""
    return tuple(
        (math.log(low), index, math.log(runner), 0)
        for low, index, runner in rows
    )


class WindowHullTests(unittest.TestCase):
    def test_templates_cover_each_nonempty_subset_in_lexicographic_order(self):
        for size in range(1, 9):
            ranks = local_masks(size)
            self.assertEqual(len(ranks), size)
            self.assertEqual(sum(map(len, ranks)), 2**size - 1)
            for rank, masks in enumerate(ranks, 1):
                self.assertEqual(len(masks), math.comb(size, rank))
                self.assertEqual(masks, tuple(sorted(set(masks))))
                for mask in masks:
                    self.assertEqual(mask, tuple(sorted(set(mask))))
                    self.assertEqual(len(mask), rank)
                    self.assertTrue(0 <= mask[0] <= mask[-1] < size)

    def test_a_and_c_rank_witnesses(self):
        # A's minimizing pair (0, 2) is not nested with (1,), but rank two
        # lies above the lower hull. Only exposed witnesses must be nested.
        a = summary((3, 1, 4), (11, 1, 12), (33, 0, math.inf))
        self.assertEqual(refine_window((0, 2, 1), a, TOL), (1, 0, 2))
        # Both C signs expose every rank with the same squared scales.
        c = summary((1, 0, 3), (2, 1, 3), (6, 0, 12), (24, 0, math.inf))
        self.assertEqual(refine_window((0, 1, 2, 3), c, TOL), (0, 2, 1, 3))

    def test_g_conditioning_and_original_id_tie(self):
        first = summary((1, 1, 4), (4, 0, math.inf))
        second = summary((Fraction(11, 4), 1, 3), (Fraction(33, 4), 0, math.inf))
        self.assertEqual(refine_window((3, 0), first, TOL), (3, 0))
        self.assertEqual(refine_window((2, 1), second, TOL), (2, 1))
        tied = summary((4, 0, math.inf), (16, 0, math.inf))
        self.assertEqual(refine_window((1, 0), tied, TOL), (0, 1))
        self.assertEqual(refine_window((2,), summary((7, 0, math.inf)), TOL), (2,))

    def test_f_flat_tail_windows_tolerate_rounded_log_slopes(self):
        flat = summary((30, 0, math.inf), (900, 0, math.inf), (27000, 0, math.inf))
        for labels in ((3, 4, 5), (6, 7, 8), (8, 6, 7)):
            self.assertEqual(refine_window(labels, flat, TOL), tuple(sorted(labels)))

    def test_near_minimum_and_near_edge_are_unresolved(self):
        last = (2.0, 0, math.inf, 0)
        with self.assertRaisesRegex(ValueError, "rank minimum"):
            refine_window((1, 0), [(1.0, 1, 1.0 + 1e-14, 0), last], TOL)
        for offset in (-1e-14, 1e-14):
            with self.assertRaisesRegex(ValueError, "hull"):
                refine_window((1, 0), [(1.0 + offset, 1, 3.0, 0), last], TOL)
        # Exactly collinear ranks refine the edge by ID.
        self.assertEqual(refine_window((1, 0), [(1.0, 1, 3.0, 0), last], TOL), (0, 1))

    def test_non_nested_exposed_masks_rejected(self):
        rows = summary((1, 0, 2), (2, 2, 3), (8, 0, math.inf))
        with self.assertRaisesRegex(ValueError, "non-nested"):
            refine_window((4, 1, 7), rows, TOL)

    def test_failed_or_nonfinite_rank_cannot_hide_behind_a_flat_edge(self):
        for low, runner, status, reason in (
            (0.0, math.inf, 1, "zero weight"),
            (0.0, math.inf, 2, "failed subset"),
            (math.nan, math.inf, 0, "nonfinite"),
            (-math.inf, math.inf, 0, "nonfinite"),
            (0.0, math.nan, 0, "rank minimum"),
        ):
            with self.subTest(low=low, runner=runner, status=status):
                with self.assertRaisesRegex(ValueError, reason):
                    refine_window((5,), [(low, 0, runner, status)], TOL)
