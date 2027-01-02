import math
import unittest

from guarded_lattice_pruning._score_order import rank_scores


class ScoreOrderTests(unittest.TestCase):
    def test_roundoff_in_a_tie_uses_original_labels(self):
        scores = (math.nextafter(1.5, 2), 3.0, 1.5, 0.0, 0.0)
        order, uncertain = rank_scores(scores, 1e-14)
        self.assertEqual(order, (3, 4, 0, 2, 1))
        self.assertEqual(uncertain, ((3, 4), (0, 2)))

    def test_close_pairs_do_not_form_a_transitive_chain(self):
        for scale in (2.0**-200, 1.0, 2.0**200):
            scores = tuple(scale * x for x in (102, 101, 100, 0.01, 0))
            order, uncertain = rank_scores(scores, 0.01)
            self.assertEqual(order, (4, 3, 1, 2, 0))
            self.assertEqual(uncertain, ((1, 2),))

    def test_reject_invalid_scores_and_tolerances(self):
        for bad in (math.inf, -math.inf, math.nan, -1.0):
            with self.assertRaises(ValueError):
                rank_scores((0.0, bad), 1e-14)
        for bad in (math.nan, -1.0, 1.0):
            with self.assertRaises(ValueError):
                rank_scores((1.0,), bad)
