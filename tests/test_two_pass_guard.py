import unittest
from fractions import Fraction
from itertools import permutations, product

from guarded_lattice_pruning import segment_guard, two_pass_guard


def _prefixes(order):
    return tuple(frozenset(order[:i]) for i in range(len(order) + 1))


def _feasible_paths(baseline_masks, candidate_masks, losses):
    """Enumerate complete safe paths using explicit sets for containment."""
    choices = [
        (s, f) if s != f and losses[f] <= losses[s] else (s,)
        for s, f in zip(baseline_masks, candidate_masks)
    ]
    return [
        path for path in product(*choices)
        if all(left < right for left, right in zip(path, path[1:]))
    ]


class TwoPassGuardTests(unittest.TestCase):
    def test_fixture_a_switches_to_the_better_pair(self):
        baseline = (0, 2, 1)
        candidate = (1, 0, 2)
        baseline_losses = (0, Fraction(11, 9), 23, 26)
        candidate_losses = (0, 3, Fraction(38, 9), 26)
        inputs = baseline, candidate, baseline_losses, candidate_losses
        self.assertEqual(segment_guard(*inputs), baseline)
        order = two_pass_guard(*inputs)
        self.assertEqual(order, (0, 1, 2))
        pair_losses = {
            frozenset(baseline[:2]): baseline_losses[2],
            frozenset(candidate[:2]): candidate_losses[2],
        }
        self.assertEqual(pair_losses[frozenset(order[:2])], Fraction(38, 9))

    def test_forward_veto_prevents_unreachable_win(self):
        baseline = (0, 1, 2)
        order = two_pass_guard(baseline, (1, 2, 0), (0, 1, 4, 6), (0, 2, 3, 6))
        self.assertEqual(order, baseline)

    def test_backward_veto_prevents_dead_end(self):
        baseline = (0, 1, 2, 3)
        order = two_pass_guard(
            baseline, (3, 0, 1, 2), (0, 2, 4, 6, 8), (0, 1, 5, 7, 8),
        )
        self.assertEqual(order, baseline)

    def test_all_ties_choose_candidate_without_mutating_inputs(self):
        inputs = ([0, 1, 2], [2, 0, 1], [0, 1, 2, 3], [0, 1, 2, 3])
        before = tuple(values.copy() for values in inputs)
        self.assertEqual(two_pass_guard(*inputs), (2, 0, 1))
        self.assertEqual(inputs, before)

    def test_common_cut_allows_switch_after_an_exact_loss(self):
        higher = 1 + Fraction(1, 2**60)
        order = two_pass_guard(
            (0, 1, 2, 3), (1, 0, 3, 2),
            (0, 1, 2, 3, 4), (0, higher, 2, 3, 4),
        )
        self.assertEqual(order, (0, 1, 3, 2))

    def test_equal_label_sums_do_not_imply_equal_masks(self):
        # The rank-two masks {0, 3} and {1, 2} have the same sum.
        baseline = (0, 3, 1, 2)
        order = two_pass_guard(
            baseline, (1, 2, 0, 3), (0, 2, 4, 6, 8), (0, 3, 3, 7, 8),
        )
        self.assertEqual(order, baseline)

    def test_rejects_invalid_orders_and_losses(self):
        for error, candidate, curve in (
            (TypeError, (True, 0), (0, 1, 2)),
            (TypeError, (1, 0), (0, 1.0, 2)),
            (TypeError, (1, 0), (0, False, 2)),
            (ValueError, (1, 1), (0, 1, 2)),
            (ValueError, (0, 2**100), (0, 1, 2)),
            (ValueError, (1, 0), (0, 1)),
            (ValueError, (1, 0), (0, -1, 2)),
            (ValueError, (1, 0), (0, 1, 3)),
        ):
            with self.subTest(candidate=candidate, curve=curve):
                with self.assertRaises(error):
                    two_pass_guard((0, 1), candidate, (0, 1, 2), curve)

    def test_rejects_conflicting_losses_at_common_cut(self):
        with self.assertRaisesRegex(ValueError, "rank 2"):
            two_pass_guard(
                (0, 1, 2, 3), (1, 0, 3, 2),
                (0, 2, 4, 6, 8), (0, 1, 5, 7, 8),
            )

    def test_all_feasible_paths_through_four_labels(self):
        cases = 0
        for n in range(5):
            baseline = tuple(range(n))
            baseline_masks = _prefixes(baseline)
            baseline_losses = tuple(3 * i for i in range(n + 1))
            for candidate in permutations(baseline):
                candidate_masks = _prefixes(candidate)
                offsets = [
                    (0,) if s == f else (-1, 0, 1)
                    for s, f in zip(baseline_masks, candidate_masks)
                ]
                for pattern in product(*offsets):
                    with self.subTest(candidate=candidate, pattern=pattern):
                        candidate_losses = tuple(
                            3 * i + delta for i, delta in enumerate(pattern)
                        )
                        losses = dict(zip(baseline_masks, baseline_losses))
                        losses.update(zip(candidate_masks, candidate_losses))
                        paths = _feasible_paths(baseline_masks, candidate_masks, losses)

                        order = two_pass_guard(
                            baseline, candidate, baseline_losses, candidate_losses
                        )
                        self.assertIsInstance(order, tuple)
                        self.assertCountEqual(order, baseline)
                        actual = _prefixes(order)
                        self.assertIn(actual, paths)
                        for rank, mask in enumerate(actual):
                            feasible = {path[rank] for path in paths}
                            best = min(losses[m] for m in feasible)
                            self.assertEqual(losses[mask], best)
                            if candidate_masks[rank] in feasible:
                                self.assertEqual(mask, candidate_masks[rank])
                        cases += 1
        self.assertEqual(cases, 464)
