import math
import unittest
from unittest.mock import Mock

from guarded_lattice_pruning._numerical_guard import (
    NumericalPolicy, screen_comparisons, select, static_selection,
)


BASELINE = (0, 2, 1)
CANDIDATE = (1, 0, 2)
STATIC = (0.0, 11 / 9, 23.0, 26.0)
ALTERNATIVE = (0.0, 3.0, 38 / 9, 26.0)


class NumericalSelectionTests(unittest.TestCase):
    def test_screen_separates_close_comparisons_from_common_mask_conflicts(self):
        baseline, proposal = (0, 1, 2, 3), (1, 0, 3, 2)
        a = (0, 1, 3, 5, 12)
        b = (0, 1.125, 3.125, 6, math.nextafter(12, 0))
        # A caller margin can include rank 1, but cannot excuse a change
        # of the same size for the identical mask at rank 2.
        close, conflicts = screen_comparisons(
            baseline, proposal, a, b, NumericalPolicy(absolute_tolerance=0.125), 1e-5,
        )
        self.assertEqual(close, (1,))
        self.assertEqual(conflicts, (2,))

    def test_screen_uses_each_prefix_scale_including_zero(self):
        close, conflicts = screen_comparisons(
            (0, 1, 2), (1, 2, 0), (0, 0, 1e-12, 1e30), (0, 0, 2e-12, 1e30),
            NumericalPolicy(1e-4), 1e-4,
        )
        self.assertEqual(close, (1,))
        self.assertFalse(conflicts)

    def test_screen_rejects_nonfinite_values_even_at_a_common_mask(self):
        with self.assertRaises(ValueError):
            screen_comparisons(
                (0, 1), (1, 0), (0, 1, 2), (0, 1, math.nan), NumericalPolicy(), 1e-5,
            )

    def test_switch_uses_the_source_mask_at_every_rank(self):
        args = BASELINE, CANDIDATE, STATIC, ALTERNATIVE
        one = select(*args, "two_pass", NumericalPolicy(), self.fail)
        self.assertEqual(one.order, (0, 1, 2))
        self.assertEqual(one.losses, (0.0, 11 / 9, 38 / 9, 26.0))
        self.assertEqual(one.sources, ("static", "static", "candidate", "static"))
        whole = select(*args, "segment", NumericalPolicy(), self.fail)
        self.assertEqual(whole, static_selection(BASELINE, STATIC, ALTERNATIVE))

    def test_no_candidate_or_identical_order_reuses_the_curve(self):
        for candidate in (None, BASELINE):
            choice = select(
                BASELINE, candidate, STATIC, None, "two_pass", NumericalPolicy(), self.fail,
            )
            self.assertIs(choice.losses, STATIC)
            self.assertIs(choice.static_losses, STATIC)
            self.assertIs(choice.candidate_losses, None if candidate is None else STATIC)
            self.assertEqual(choice.sources, ("static",) * 4)

    def test_common_prefixes_share_static_values_despite_rounding(self):
        baseline, candidate = (0, 1, 2, 3), (1, 0, 3, 2)
        base = (0.0, 2.0, 4.0, 6.0, 8.0)
        other = (0.0, 1.0, math.nextafter(4.0, 3.0), 7.0, math.nextafter(8.0, 9.0))
        result = select(baseline, candidate, base, other, "segment", NumericalPolicy(), self.fail)
        self.assertEqual(result.order, (1, 0, 2, 3))
        self.assertEqual(result.candidate_losses, (0.0, 1.0, 4.0, 7.0, 8.0))
        self.assertEqual(result.sources, ("static", "candidate", "static", "static", "static"))

    def test_direct_values_resolve_an_ambiguous_gap_in_either_direction(self):
        policy = NumericalPolicy(relative_tolerance=0.0625, absolute_tolerance=0.125)
        self.assertEqual(policy.margin(2.0, 1.75), 0.25)
        for direct, expected in (((2.5, 1.5), (1, 0)), ((1.5, 2.5), (0, 1))):
            with self.subTest(direct=direct):
                check = Mock(return_value=direct)
                result = select(
                    (0, 1), (1, 0), (0.0, 2.0, 4.0), (0.0, 1.75, 4.0), "two_pass", policy, check,
                )
                check.assert_called_once_with(1)
                self.assertEqual(result.rechecked_ranks, (1,))
                self.assertEqual(result.vetoed_ranks, ())
                self.assertEqual(result.static_losses[1], direct[0])
                self.assertEqual(result.candidate_losses[1], direct[1])
                self.assertEqual(result.order, expected)
                self.assertEqual(result.losses[1], min(direct))

    def test_unresolved_veto_prevents_an_unreachable_later_gain(self):
        for guard in ("segment", "two_pass"):
            for gap in (0.0, 1e-14):
                with self.subTest(guard=guard, gap=gap):
                    result = select(
                        (0, 1, 2), (1, 2, 0), (0.0, 1.0, 4.0, 6.0), (0.0, 1.0, 3.0, 6.0),
                        guard, NumericalPolicy(1e-12), lambda rank: (1.0, 1.0 - gap),
                    )
                    self.assertEqual(result.rechecked_ranks, (1,))
                    self.assertEqual(result.vetoed_ranks, (1,))
                    self.assertEqual(result.sources, ("static",) * 4)
                    self.assertEqual(result.order, (0, 1, 2))

    def test_recheck_failures_propagate(self):
        args = (0, 1), (1, 0), (0.0, 1.0, 2.0), (0.0, 1.0, 2.0), "segment", NumericalPolicy()
        with self.assertRaisesRegex(RuntimeError, "failed fit"):
            select(*args, Mock(side_effect=RuntimeError("failed fit")))
        for pair in ((math.inf, 1.0), (1.0, math.nan), (-1.0, 0.0)):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                select(*args, Mock(return_value=pair))

    def test_invalid_loss_curves_fail_before_rechecking(self):
        for curve in (
            (0.0, 1.0), (1.0, 1.0, 2.0), (0.0, -1.0, 2.0),
            (0.0, math.nan, 2.0), (0.0, 1.0, math.inf),
        ):
            with self.subTest(curve=curve), self.assertRaises(ValueError):
                static_selection((0, 1), curve)
            with self.subTest(curve=curve), self.assertRaises(ValueError):
                select(
                    (0, 1), (1, 0), (0.0, 1.0, 2.0), curve, "segment", NumericalPolicy(), self.fail,
                )
        with self.assertRaises(TypeError):
            static_selection((0,), (False, 1.0))

    def test_invalid_numerical_policy(self):
        for field in NumericalPolicy._fields:
            for value in (True, None, "0.1"):
                with self.subTest(field=field, value=value), self.assertRaises(TypeError):
                    NumericalPolicy(**{field: value}).validate()
            for value in (-1.0, math.nan, math.inf):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    NumericalPolicy(**{field: value}).validate()
        with self.assertRaises(ValueError):
            NumericalPolicy(relative_tolerance=1.0).validate()
