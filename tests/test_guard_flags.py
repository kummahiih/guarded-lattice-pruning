import unittest
from itertools import permutations, product

from guarded_lattice_pruning.guards import _guard_from_flags, segment_guard, two_pass_guard


GUARDS = (("segment", segment_guard), ("two_pass", two_pass_guard))


class GuardFlagTests(unittest.TestCase):
    def test_all_permitted_flag_patterns_through_four_labels(self):
        for n in range(5):
            baseline = tuple(reversed(range(n)))
            losses = tuple(3 * r for r in range(n + 1))
            for candidate in permutations(baseline):
                choices = [
                    (True,) if set(candidate[:r]) == set(baseline[:r]) else (True, False)
                    for r in range(n + 1)
                ]
                for safe in product(*choices):
                    alternative = tuple(x if ok else x + 1 for x, ok in zip(losses, safe))
                    for name, exact in GUARDS:
                        with self.subTest(candidate=candidate, safe=safe, guard=name):
                            self.assertEqual(
                                _guard_from_flags(baseline, candidate, safe, name),
                                exact(baseline, candidate, losses, alternative),
                            )

    def test_a_veto_can_preserve_a_later_feasible_switch(self):
        inputs = [0, 2, 1], [1, 0, 2], [True, False, True, True]
        before = tuple(seq.copy() for seq in inputs)
        self.assertEqual(_guard_from_flags(*inputs, "two_pass"), (0, 1, 2))
        self.assertEqual(_guard_from_flags(*inputs, "segment"), (0, 2, 1))
        self.assertEqual(inputs, before)

    def test_common_masks_cannot_be_vetoed(self):
        for name, _ in GUARDS:
            for rank in (0, 2, 4):
                flags = [True] * 5
                flags[rank] = False
                with self.subTest(guard=name, rank=rank), self.assertRaisesRegex(
                    ValueError, f"rank {rank}"
                ):
                    _guard_from_flags((0, 1, 2, 3), (1, 0, 3, 2), flags, name)

    def test_flags_are_one_boolean_per_rank(self):
        for invalid in (1, 0, 0.0, None, "yes"):
            with self.subTest(flag=invalid), self.assertRaises(TypeError):
                _guard_from_flags((0, 1), (1, 0), (True, invalid, True), "segment")
        with self.assertRaises(TypeError):
            _guard_from_flags((0,), (0,), {0: True, 1: True}, "segment")
        for flags in ((), (True, True), (True,) * 4):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                _guard_from_flags((0, 1), (1, 0), flags, "two_pass")

    def test_orders_and_guard_checked_before_scanning(self):
        for baseline, candidate in (((0, 0), (0, 1)), ((0, 1), (2, 1)), ((0, 1), (0,))):
            with self.assertRaises(ValueError):
                _guard_from_flags(baseline, candidate, (True,) * 3, "two_pass")
        with self.assertRaises(ValueError):
            _guard_from_flags((0, 1), (1, 0), (True,) * 3, "unknown")

    def test_public_guards_reject_flags_and_floats(self):
        for name, exact in GUARDS:
            for curve in ((0, 1.0, 2), (True, False, True)):
                with self.subTest(guard=name, curve=curve), self.assertRaises(TypeError):
                    exact((0, 1), (1, 0), (0, 1, 2), curve)
