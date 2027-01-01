import unittest
from copy import deepcopy
from fractions import Fraction
from itertools import combinations
from math import prod
from unittest.mock import patch

import guarded_lattice_pruning as glp
from guarded_lattice_pruning import filtration, planner


def _singletons(H):
    return ((1,) * len(H),), H, tuple((i,) for i in range(len(H)))


H_A = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
F = _singletons(tuple(row + (0,) * 6 for row in H_A) + tuple(
    tuple(30 if i == j else 0 for j in range(9)) for i in range(3, 9)
))
G_CONDITION = _singletons(tuple(row + (0,) for row in H_A) + ((0, 0, 0, 1),))
G_TIE = _singletons(((4, 0, 0), (0, 4, 2), (0, 2, 8)))
PAIRS = (
    ((1, 2, 3, 4, 5, 6), (Fraction(3, 2), 1, -1, 1, 1, 1)),
    tuple(tuple(1 + (i + 1) * (i == j) for j in range(6)) for i in range(6)),
    ((4, 1), (3, 0), (2, 5)),
)


def _det(rows):
    """Expand small minors by cofactors, independently of the library's LU."""
    if not rows:
        return Fraction(1)
    return sum(
        (-1)**j * x * _det([row[:j] + row[j + 1:] for row in rows[1:]])
        for j, x in enumerate(rows[0]) if x
    )


def _delta(W, H, groups, labels):
    columns = [i for label in labels for i in groups[label]]
    minor = [[H[i][j] for j in columns] for i in columns]
    return _det(minor) * prod(sum(row[i]**2 for row in W) for i in columns)


class ConditionalWindowTests(unittest.TestCase):
    def checked_order(self, inputs, size):
        """Check the actual blocks passed to each local flag against full minors."""
        static, _ = glp.static_order(*inputs)
        with patch.object(filtration, "exact_flag", wraps=glp.exact_flag) as flag:
            order, fallbacks = glp.window_order(*inputs, size)
        self.assertEqual(fallbacks, ())
        starts = range(0, len(static), size)
        for start, call in zip(starts, flag.call_args_list, strict=True):
            earlier = static[:start]
            labels = sorted(static[start:start + size])
            self.assertEqual(len(call.args[2]), len(labels))
            self.assertCountEqual(order[:start + size], static[:start + size])
            base = _delta(*inputs, earlier)
            for rank in range(len(labels) + 1):
                for subset in combinations(range(len(labels)), rank):
                    with self.subTest(start=start, subset=subset):
                        added = tuple(labels[i] for i in subset)
                        ratio = _delta(*inputs, earlier + added) / base
                        self.assertEqual(_delta(*call.args, subset), ratio)
        return order

    def test_g_conditions_on_earlier_deletions(self):
        # The second window (2, 1) has diagonal (11/4, 3) after eliminating
        # (3, 0). Its unconditioned diagonal (9, 3) would reverse the order.
        self.assertEqual(glp.static_order(*G_CONDITION)[0], (3, 0, 2, 1))
        self.assertEqual(self.checked_order(G_CONDITION, 2), (3, 0, 2, 1))

    def test_g_tie_uses_original_ids_and_full_guard_rejects_first_move(self):
        order = self.checked_order(G_TIE, 2)
        self.assertEqual(order, (0, 1, 2))
        for guard in ("segment", "two_pass"):
            with self.subTest(guard=guard):
                result = glp.plan(*G_TIE, (), candidate=order, guard=guard)
                self.assertEqual(result.static_order, (1, 0, 2))
                self.assertEqual(result.candidate_losses[1], 4)
                self.assertEqual(result.losses[1], Fraction(7, 2))
                self.assertEqual(result.order, result.static_order)
                self.assertEqual(result.exposed_masks, ())

    def test_noncontiguous_pairs_keep_original_scales_and_short_final_window(self):
        inputs = [list(map(list, matrix)) for matrix in PAIRS]
        before = deepcopy(inputs)
        self.assertEqual(self.checked_order(inputs, 2), (1, 0, 2))
        self.assertEqual(inputs, before)

    def test_full_window_recovers_flag_and_width_one_recovers_static(self):
        for inputs in (_singletons(H_A), G_CONDITION, G_TIE, PAIRS):
            with self.subTest(inputs=inputs):
                full = self.checked_order(inputs, len(inputs[2]))
                self.assertEqual(full, glp.exact_flag(*inputs)[0])
                self.assertEqual(self.checked_order(inputs, 1), glp.static_order(*inputs)[0])

    def test_f_local_enumeration_and_both_full_layer_guards(self):
        order = self.checked_order(F, 3)
        self.assertEqual(order, (1, 0, 2, 3, 4, 5, 6, 7, 8))
        with patch.object(planner, "exact_flag") as global_flag:
            two_pass = glp.plan(*F, (2,), candidate=order)
            segment = glp.plan(*F, (2,), candidate=order, guard="segment")
        global_flag.assert_not_called()
        for result in (two_pass, segment):
            self.assertEqual(result.exposed_masks, ())
            self.assertIsNone(result.fallback_reason)
            self.assertEqual(result.candidate_losses, glp.loss_curve(*F, order))
        self.assertEqual(two_pass.losses[2], Fraction(38, 9))
        self.assertEqual(two_pass.fits[2][2], Fraction(38, 9))
        self.assertEqual(segment.losses, segment.static_losses)
        self.assertEqual(segment.fits[2][2], 23)
        self.assertIsNone(glp.plan(*F, ()).candidate_order)

    def test_one_forward_pass_across_windows(self):
        with patch.object(
            filtration, "_eliminate_last", wraps=filtration._eliminate_last
        ) as step:
            glp.window_order(*F, 3)
        # Only the first two windows need elimination to condition the third.
        calls = step.call_args_list
        self.assertEqual([call.args[1] for call in calls], [8, 7, 6, 5, 4, 3])
        self.assertTrue(all(call.args[0] is calls[0].args[0] for call in calls))

    def test_zero_column_fallback_still_conditions_the_next_window(self):
        _, H, groups = G_CONDITION
        result = glp.window_order(((1, 1, 1, 0),), H, groups, 2)
        self.assertEqual(result, ((3, 0, 2, 1), (0,)))

    def test_zero_columns_only_disable_their_own_windows(self):
        # Extend the G tie with two more channels, then pair each channel
        # with an independent column. Groups 2 and 4 contain a zero column.
        H = tuple(row + (0,) * 7 for row in G_TIE[1]) + tuple(
            tuple(x if i == j else 0 for j in range(10))
            for i, x in enumerate((5, 9, 1, 1, 1, 1, 1), start=3)
        )
        W = ((1, 1, 1, 1, 1, 1, 1, 0, 1, 0),)
        groups = tuple((i, i + 5) for i in range(5))
        self.assertEqual(glp.static_order(W, H, groups)[0], (1, 0, 3, 2, 4))
        self.assertEqual(glp.window_order(W, H, groups, 2), ((0, 1, 3, 2, 4), (1, 2)))

    def test_window_size_is_an_integer_from_one_through_eight(self):
        self.assertEqual(self.checked_order(F, 8)[-1], 8)
        for size in (-1, 0, 9):
            with self.subTest(size=size), self.assertRaises(ValueError):
                glp.window_order(*G_TIE, size)
        for size in (True, False, 2.0, Fraction(2), "2"):
            with self.subTest(size=size), self.assertRaises(TypeError):
                glp.window_order(*G_TIE, size)

    def test_bad_full_moment_raises_even_with_zero_scales(self):
        for H in (((2, 1), (0, 2)), ((1, 1), (1, 1)), ((1, 2), (2, 1))):
            with self.subTest(H=H), self.assertRaises(ValueError):
                glp.window_order(((0, 1),), H, ((0,), (1,)), 1)

    def test_requires_exact_matrices_and_whole_partition(self):
        for invalid in (True, 1.0):
            with self.subTest(value=invalid):
                with self.assertRaises(TypeError):
                    glp.window_order(((invalid,),), ((1,),), ((0,),), 1)
                with self.assertRaises(TypeError):
                    glp.window_order(((1,),), ((invalid,),), ((0,),), 1)
        with self.assertRaises(ValueError):
            glp.window_order(((1, 1, 1),), H_A, ((0, 2), (1,)), 2)
