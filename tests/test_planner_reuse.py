import unittest
from contextlib import contextmanager
from fractions import Fraction
from unittest.mock import Mock, patch

import guarded_lattice_pruning as glp
from guarded_lattice_pruning import filtration, planner, reconstruction, sensitivity


def _singletons(n):
    return tuple((i,) for i in range(n))


H_A = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
H_C = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))
H_D = tuple(tuple(Fraction(x, 7) for x in row) for row in H_A)
H_E = (
    (6, 5, 2, 0, 0),
    (5, 16, 12, 0, 0),
    (2, 12, 16, 0, 0),
    (0, 0, 0, 24, 24),
    (0, 0, 0, 24, 32),
)
H_F = tuple(row + (0,) * 6 for row in H_A) + tuple(
    tuple(30 if i == j else 0 for j in range(9)) for i in range(3, 9)
)
FIXTURES = {
    "A": (((1, 1, 1),), H_A, _singletons(3)),
    "B": (((1, 1),), ((2, 1), (1, 2)), _singletons(2)),
    "C-": (((1, 1, -1, 1),), H_C, _singletons(4)),
    "C+": (((1, 1, 1, 1),), H_C, _singletons(4)),
    "D": (((1, 1, 1),), H_D, _singletons(3)),
    "E": (((1, 1, -1, 1, 1),), H_E, _singletons(5)),
    "F": (((1,) * 9,), H_F, _singletons(9)),
    "zero column": (((1, 0, 0, 1), (0, 1, 0, 1)), H_C, ((2, 1), (3, 0))),
}


def _direct_plan(W, H, groups, budgets, *, candidate="exact", guard="two_pass"):
    """Reproduce the original planner with direct scores, curves and prefix sets."""
    baseline, _ = glp.static_order(W, H, groups)
    static = glp.loss_curve(W, H, groups, baseline)
    order, losses = baseline, static
    proposal = alternative = reason = None
    exposed = ()
    if candidate == "exact":
        try:
            proposal, exposed, _ = glp.exact_flag(W, H, groups)
        except filtration.FlagUnavailable as error:
            reason = str(error)
        else:
            alternative = glp.loss_curve(W, H, groups, proposal)
            select = glp.two_pass_guard if guard == "two_pass" else glp.segment_guard
            order = select(baseline, proposal, static, alternative)
            losses = tuple(
                static[r] if set(order[:r]) == set(baseline[:r]) else alternative[r]
                for r in range(len(groups) + 1)
            )
    fits = {}
    for r in sorted(set(budgets)):
        deleted = tuple(i for label in order[:r] for i in groups[label])
        fits[r] = glp.refit(W, H, deleted)
    return planner.Plan(
        baseline, proposal, exposed, static, alternative, order, losses, reason, fits,
    )


@contextmanager
def _count_refits():
    # The original scoring routines and planner have separate imports of refit.
    calls = Mock(wraps=glp.refit)
    with (
        patch.object(glp, "refit", calls),
        patch.object(reconstruction, "refit", calls),
        patch.object(sensitivity, "refit", calls),
        patch.object(planner, "refit", calls),
    ):
        yield calls


class PlannerReuseTests(unittest.TestCase):
    def checked_plan(self, inputs, budgets, **options):
        with (
            _count_refits() as refit,
            patch.object(
                planner, "shared_static_order", wraps=glp.shared_static_order
            ) as score,
            patch.object(planner, "sweep_losses", wraps=glp.sweep_losses) as sweep,
            patch.object(filtration, "factor_spd", wraps=filtration.factor_spd) as factor,
        ):
            result = glp.plan(*inputs, iter(budgets), **options)

        score.assert_called_once()
        subsets = 2 ** len(inputs[2]) - 1 if result.candidate_order is not None else 0
        self.assertEqual(factor.call_count, subsets)
        orders = {result.static_order, result.candidate_order} - {None}
        self.assertCountEqual([call.args[3] for call in sweep.call_args_list], orders)
        self.assertEqual(refit.call_count, len(set(budgets)))
        self.assertEqual(result, _direct_plan(*inputs, budgets, **options))
        for r, (_, _, loss) in result.fits.items():
            self.assertEqual(loss, result.losses[r])
        return result

    def test_all_ranks_match_direct_for_both_guards_and_static_only(self):
        for name, inputs in FIXTURES.items():
            budgets = range(len(inputs[2]) + 1)
            for guard in ("segment", "two_pass"):
                for candidate in ("exact", None):
                    with self.subTest(fixture=name, guard=guard, candidate=candidate):
                        self.checked_plan(inputs, budgets, guard=guard, candidate=candidate)

    def test_identical_orders_share_the_curve_without_any_fits(self):
        result = self.checked_plan(FIXTURES["B"], ())
        self.assertEqual(result.candidate_order, result.static_order)
        self.assertIs(result.candidate_losses, result.static_losses)
        self.assertEqual(result.fits, {})

    def test_repeated_unsorted_budgets_include_both_endpoints(self):
        result = self.checked_plan(FIXTURES["A"], (3, 2, 0, 3, 0, 2))
        self.assertEqual(tuple(result.fits), (0, 2, 3))
        self.assertEqual(result.fits[3], ((), ((),), 26))

    def test_sparse_request_still_guards_after_paths_rejoin(self):
        # C- followed by an independent, more expensive C+. The first block
        # chooses the flag. At rank six the static mask wins despite a different
        # deletion sequence and no request for that rank.
        H = tuple(row + (0,) * 4 for row in H_C) + tuple(
            (0,) * 4 + tuple(10 * x for x in row) for row in H_C
        )
        inputs = ((1, 1, -1, 1, 1, 1, 1, 1),), H, _singletons(8)
        for guard in ("segment", "two_pass"):
            with self.subTest(guard=guard):
                result = self.checked_plan(inputs, (2,), guard=guard)
                self.assertEqual(result.order, (0, 2, 1, 3, 4, 5, 6, 7))
                self.assertEqual(result.losses[2], 2)
                self.assertEqual(result.static_losses[3], result.candidate_losses[3])
                self.assertEqual(result.losses[6], 18 + 10 * Fraction(50, 21))
                self.assertLess(result.losses[6], result.candidate_losses[6])

    def test_eight_group_midpoint_and_no_requests(self):
        # Same two-output input as case(8, 8) in the archived MVP diagnostics.
        v = tuple((3 * i + 2) % 7 - 3 for i in range(8))
        H = tuple(
            tuple((i + 1) * (i == j) + 1 + v[i] * v[j] for j in range(8))
            for i in range(8)
        )
        W = ((1,) * 8, tuple((5 * i + 1) % 7 - 3 for i in range(8)))
        inputs = W, H, _singletons(8)
        with _count_refits() as direct:
            _direct_plan(*inputs, (4,))
        self.assertEqual(direct.call_count, 27)

        for budgets in ((4,), ()):
            with self.subTest(budgets=budgets):
                result = self.checked_plan(inputs, budgets)
                self.assertNotEqual(result.static_order, result.candidate_order)
