"""GLP-25 offline scoring on invented hidden states, vectors and metric curves."""

from fractions import Fraction
from math import log2
import unittest

import numpy as np

from guarded_lattice_pruning._minilm_retrieval import (
    Retrieval, embedding, paired_summary, retrieve,
)
from guarded_lattice_pruning.evaluation import RetrievalMetrics


WIDTHS = (1384, 1232, 1072, 920, 768, 616, 384)


def curve(hit):
    rows = {f"q{i:03}": RetrievalMetrics(float(hit(i)), Fraction(hit(i))) for i in range(300)}
    rate = sum(row.ndcg_at_10 for row in rows.values()) / 300
    return dict.fromkeys(WIDTHS, Retrieval(rate, rate, rows))


class MiniLMRetrievalTests(unittest.TestCase):
    def test_padding_excluded_before_normalization(self):
        hidden = np.array([[[3, 0], [0, 4], [500, -900]]], dtype=np.float32)
        result = embedding(hidden, [[1, 1, 0]])
        np.testing.assert_array_equal(result, np.array([0.6, 0.8], dtype=np.float32), strict=True)

    def test_invalid_states_masks_and_norms(self):
        x = np.ones((1, 2, 3), dtype=np.float32)
        for hidden in (x[0], x.repeat(2, axis=0), x.astype(float), x * np.nan, x * 0):
            with self.assertRaises(ValueError):
                embedding(hidden, [[1, 1]])
        for mask in ([[0, 0]], [[2, 0]], [[1]], [[1., 0.]]):
            with self.assertRaises(ValueError):
                embedding(x, mask)

    def test_id_ties_and_unjudged_hits_at_cutoff(self):
        corpus = {f"d{i:02}": [1., 0.] for i in reversed(range(11))}
        scores = retrieve({"a": [1., 0.], "b": [0., 1.]}, corpus,
                          {"a": iter([("d01", 1), ("d10", 1)]), "b": []})
        self.assertAlmostEqual(scores.ndcg_at_10, 0.5 / (log2(3) + 1))
        self.assertEqual(scores.recall_at_10, 0.25)
        self.assertEqual(scores.per_query["a"].recall_at_10, Fraction(1, 2))
        with self.assertRaises(TypeError):
            scores.per_query["b"] = scores.per_query["a"]

    def test_fp64_product_resolves_fp32_tie(self):
        a, b = np.array([[1, 0], [1, 1e-4]], dtype=np.float32)
        self.assertEqual(a @ b, b @ b)
        result = retrieve({"q": b}, {"a": a, "b": b}, {"q": [("b", 1)]})
        self.assertEqual(result.ndcg_at_10, 1)

    def test_reject_incomplete_or_inconsistent_rankings(self):
        for docs in ({}, {"a": [1.]}, {"a": [0., 0.]}, {"a": [0., np.inf]}, {"q": [1., 0.]}):
            with self.assertRaises(ValueError):
                retrieve({"q": [1., 0.]}, docs, {"q": []})
        for judgments in ({}, {"q": [("unknown", 1)]}, {"q": [("a", 1)] * 2}):
            with self.assertRaises(ValueError):
                retrieve({"q": [1., 0.]}, {"a": [1., 0.]}, judgments)

    def test_bootstrap_keeps_whole_queries_paired_across_widths(self):
        base, odd, even = curve(lambda i: 0), curve(lambda i: i % 2), curve(lambda i: 1 - i % 2)
        # Each query gains at precisely one width. Every draw has the same mean.
        result = paired_summary(base | {1384: odd[1384], 1232: even[1232]}, base)
        for value in result:
            self.assertAlmostEqual(value, 1 / 7)
        # Insertion order may differ across runs. Pair scores by query ID.
        reversed_odd = {w: row._replace(per_query=dict(reversed(row.per_query.items())))
                        for w, row in odd.items()}
        self.assertEqual(paired_summary(odd, reversed_odd), (0., 0., 0., 0.))
        varying = paired_summary(odd, base)
        self.assertEqual(varying, paired_summary(odd, base))
        self.assertEqual(varying.ndcg_delta, 0.5)
        self.assertLess(varying.lower, 0.5)
        self.assertGreater(varying.upper, 0.5)

    def test_incomplete_primary_curve_fails(self):
        base = curve(lambda i: 0)
        missing = base.copy()
        del missing[920]
        with self.assertRaisesRegex(ValueError, "widths"):
            paired_summary(missing, base)
        altered = dict(base[920].per_query)
        altered["other"] = altered.pop("q000")
        with self.assertRaisesRegex(ValueError, "queries"):
            paired_summary(base, base | {920: base[920]._replace(per_query=altered)})
