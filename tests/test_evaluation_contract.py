import unittest
from fractions import Fraction
from math import log2
from unittest.mock import patch

from guarded_lattice_pruning import plan
from guarded_lattice_pruning.evaluation import (
    matched_budgets, rank_documents, score_retrieval,
)


class BudgetTests(unittest.TestCase):
    def test_seven_requests_at_minilm_width(self):
        requests = tuple(Fraction(p, 100) for p in (10, 20, 30, 40, 50, 60, 75))
        widths = (1384, 1232, 1072, 920, 768, 616, 384)
        budgets = matched_budgets(1536)
        self.assertEqual(budgets.original_width, 1536)
        self.assertEqual(budgets.assignments, tuple(zip(requests, widths)))
        self.assertEqual(tuple(row.retained_width for row in budgets.rows), widths)
        self.assertEqual(budgets.deleted_groups(1), (152, 304, 464, 616, 768, 920, 1152))
        for row, width in zip(budgets.rows, widths):
            self.assertEqual(row.realized_fraction, Fraction(1536 - width, 1536))

    def test_exact_midpoint_and_both_neighbors_with_nondividing_alignment(self):
        # Whole groups of six and alignment eight allow only 24, 48 and 72.
        tie, gap = Fraction(3, 8), Fraction(1, 2**60)
        budgets = matched_budgets(96, (6,), 8, requests=(tie - gap, tie, tie + gap))
        self.assertEqual(budgets.assignments, ((tie - gap, 72), (tie, 72), (tie + gap, 48)))

    def test_group_sizes_share_widths_but_have_different_planner_ranks(self):
        requests = (Fraction(1, 2), Fraction(4, 5))
        budgets = matched_budgets(60, (4, 6), 2, requests=requests)
        self.assertEqual(tuple(row.retained_width for row in budgets.rows), (36, 12))
        self.assertEqual(budgets.deleted_groups(4), (6, 12))
        self.assertEqual(budgets.deleted_groups(6), (4, 8))
        with self.assertRaises(ValueError):
            budgets.deleted_groups(5)

    def test_duplicate_requests_and_collisions_keep_their_mapping(self):
        a, b, c = Fraction(1, 5), Fraction(3, 5), Fraction(1, 10)
        budgets = matched_budgets(20, requests=iter((a, b, c, a)))
        self.assertEqual(budgets.original_width, 20)
        self.assertEqual(budgets.assignments, ((a, 16), (b, 8), (c, 16), (a, 16)))
        self.assertEqual(budgets.rows, ((16, a, (a, c, a)), (8, b, (b,))))
        self.assertEqual(budgets.deleted_groups(1), (4, 12))

    def test_near_endpoints_require_both_deletion_and_retention(self):
        tiny = Fraction(1, 10**20)
        budgets = matched_budgets(24, (8,), requests=(tiny, 1 - tiny))
        self.assertEqual(budgets.assignments, ((tiny, 16), (1 - tiny, 8)))
        self.assertEqual(budgets.deleted_groups(8), (1, 2))

    def test_no_legal_reduction(self):
        for width, sizes in ((7, (1,)), (16, (16,)), (24, (6, 8))):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "no legal"):
                matched_budgets(width, sizes)

    def test_invalid_constraints_and_requests(self):
        for args in ((0,), (32, ()), (32, (0,)), (32, (3,)), (32, (1,), -1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                matched_budgets(*args)
        for args in ((32.0,), (32, (True,)), (32, (1,), 8.0)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                matched_budgets(*args)
        for requests in ((), (0,), (1,), (Fraction(-1, 2),), (Fraction(3, 2),)):
            with self.subTest(requests=requests), self.assertRaises(ValueError):
                matched_budgets(32, requests=requests)
        for request in (True, 0.5):
            with self.subTest(request=request), self.assertRaises(TypeError):
                matched_budgets(32, requests=(request,))

    def test_fixture_a_plans_once_before_held_out_scoring(self):
        weights = ((1, 1, 1),)
        moment = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
        groups = ((0,), (1,), (2,))
        budgets = matched_budgets(3, alignment=1)
        result = plan(weights, moment, groups, budgets.deleted_groups(1))
        self.assertEqual(tuple(result.fits), (1, 2))
        self.assertEqual(result.losses[2], Fraction(38, 9))
        for rank, row in zip(result.fits, budgets.rows, strict=True):
            self.assertEqual(len(result.fits[rank][0]), row.retained_width)

        # Neither scoring nor matching budgets needs access to a layer planner.
        with (
            patch("guarded_lattice_pruning.planner.plan") as planner,
            patch("guarded_lattice_pruning.plan", planner),
        ):
            for grade in (0, 1):
                score = score_retrieval({"q": ("a",)}, {"q": (("a", grade),)})
                self.assertEqual(score.recall_at_10, grade)
                self.assertEqual(matched_budgets(3, alignment=1), budgets)
            planner.assert_not_called()


class RetrievalTests(unittest.TestCase):
    def test_perfect_and_reversed_graded_rankings(self):
        grades = {"q": (("low", 1), ("high", 3))}
        perfect = score_retrieval({"q": ("high", "low")}, grades)
        self.assertEqual(perfect.ndcg_at_10, 1)
        self.assertEqual(perfect.recall_at_10, 1)
        reverse = score_retrieval({"q": ("low", "high")}, grades)
        self.assertAlmostEqual(reverse.ndcg_at_10, (1 + 3 / log2(3)) / (3 + 1 / log2(3)))
        self.assertEqual(reverse.recall_at_10, 1)

    def test_unjudged_document_still_takes_rank_one(self):
        result = score_retrieval({"q": ("unknown", "hit")}, {"q": (("hit", 1),)})
        self.assertAlmostEqual(result.ndcg_at_10, 1 / log2(3))
        self.assertEqual(result.recall_at_10, 1)

    def test_short_ranking_uses_all_judgments_for_the_ideal(self):
        result = score_retrieval({"q": ("low",)}, {"q": (("low", 1), ("missing", 2))})
        self.assertAlmostEqual(result.ndcg_at_10, 1 / (2 + 1 / log2(3)))
        self.assertEqual(result.recall_at_10, Fraction(1, 2))

    def test_ten_hit_cutoff_applies_to_ideal_but_not_recall_denominator(self):
        docs = tuple(map(str, range(11)))
        result = score_retrieval({"q": docs}, {"q": ((doc, 1) for doc in docs)})
        self.assertEqual(result.ndcg_at_10, 1)
        self.assertIsInstance(result.recall_at_10, Fraction)
        self.assertEqual(result.recall_at_10, Fraction(10, 11))

    def test_ties_break_by_id_before_cutoff_and_close_scores_stay_distinct(self):
        higher = 1 + Fraction(1, 2**60)
        scores = [("b", 1), ("a", 1)] + [(f"x{i}", higher) for i in range(9)]
        ranked = rank_documents(scores)
        self.assertEqual(ranked, tuple(f"x{i}" for i in range(9)) + ("a", "b"))
        self.assertEqual(rank_documents(reversed(scores)), ranked)
        result = score_retrieval({"q": ranked}, {"q": (("a", 1), ("b", 1))})
        self.assertAlmostEqual(result.ndcg_at_10, (1 / log2(11)) / (1 + 1 / log2(3)))
        self.assertEqual(result.recall_at_10, Fraction(1, 2))

    def test_queries_average_equally_including_empty_relevance_and_no_hits(self):
        rankings = {"hit": ("a",), "empty": ("a",), "zero": ("a",), "miss": ()}
        grades = {
            "hit": (("a", 1),), "empty": (), "zero": (("a", 0),),
            "miss": (("a", 2), ("b", 1)),
        }
        result = score_retrieval(rankings, grades)
        self.assertEqual(result.ndcg_at_10, 0.25)
        self.assertEqual(result.recall_at_10, Fraction(1, 4))

    def test_duplicate_documents_are_invalid_even_after_the_cutoff(self):
        docs = tuple(map(str, range(10))) + ("0",)
        with self.assertRaises(ValueError):
            score_retrieval({"q": docs}, {"q": ()})
        with self.assertRaises(ValueError):
            score_retrieval({"q": ()}, {"q": (("a", 1), ("a", 0))})
        with self.assertRaises(ValueError):
            rank_documents((("a", 2), ("a", 1)))

    def test_query_sets_must_match_and_be_nonempty(self):
        for rankings, grades in (({}, {}), ({"a": ()}, {"b": ()}), ({}, {"a": ()})):
            with self.subTest(rankings=rankings, grades=grades), self.assertRaises(ValueError):
                score_retrieval(rankings, grades)

    def test_require_explicit_rankings_and_nonempty_ids(self):
        with self.assertRaises(TypeError):
            score_retrieval({"q": "abc"}, {"q": (("a", 1),)})
        with self.assertRaises(ValueError):
            score_retrieval({"": ()}, {"": ()})
        with self.assertRaises(ValueError):
            score_retrieval({"q": ("",)}, {"q": ()})
        with self.assertRaises(ValueError):
            rank_documents(((1, 2),))

    def test_invalid_grades_and_scores(self):
        with self.assertRaises(ValueError):
            score_retrieval({"q": ("a",)}, {"q": (("a", -1),)})
        for value in (True, 1.0):
            with self.subTest(value=value), self.assertRaises(TypeError):
                score_retrieval({"q": ("a",)}, {"q": (("a", value),)})
            with self.subTest(value=value), self.assertRaises(TypeError):
                rank_documents((("a", value),))
