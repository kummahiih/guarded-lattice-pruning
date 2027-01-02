import math
import unittest

from guarded_lattice_pruning._greedy_path import greedy_path


class GreedyPathTests(unittest.TestCase):
    def path(self, *rows, interval=10, tolerance=1e-12):
        batches = iter(rows)
        self.trace = []

        def refresh(live):
            return tuple(live), True

        def remove(state, index):
            labels, _ = state
            return labels[:index] + labels[index + 1:], False

        def score(state):
            self.trace.append(state)
            values = next(batches)
            self.assertEqual(len(values), len(state[0]))
            return values, tolerance

        return greedy_path(len(rows[0]), interval, refresh=refresh, remove=remove, score=score)

    def test_e_marginals_follow_live_ids_across_periodic_refreshes(self):
        path = self.path(
            (4, 112 / 23, 448 / 71, 6, 8), (63 / 4, 175 / 16, 6, 8),
            (63 / 4, 175 / 16, 98), (81 / 16, 98), (98,), interval=2,
        )
        self.assertEqual(self.trace, [
            ((0, 1, 2, 3, 4), True), ((1, 2, 3, 4), False), ((1, 2, 4), True),
            ((1, 4), False), ((4,), True),
        ])
        self.assertEqual(path.order, (0, 3, 2, 1, 4))
        self.assertEqual(path.estimates, (0, 4, 10, 335 / 16, 26, 124))
        self.assertEqual(path.rebases, {3: "scheduled", 5: "scheduled"})
        self.assertEqual(path.evaluations, 15)

    def test_failed_alternative_retries_entire_batch_at_same_prefix(self):
        for bad in (math.nan, math.inf, -1):
            with self.subTest(bad=bad):
                path = self.path((2, 1, 5), (bad, 2), (1, 3), (4,))
                self.assertEqual(self.trace[1:3], [((0, 2), False), ((0, 2), True)])
                self.assertEqual(path.order, (1, 0, 2))
                self.assertEqual(path.estimates, (0, 1, 2, 6))
                self.assertEqual(path.evaluations, 8)
                self.assertEqual(path.rebases, {2: "failed update or precision block"})

    def test_persistent_failure_stops_after_one_retry(self):
        with self.assertRaisesRegex(ValueError, "fresh greedy scores at rank 2"):
            self.path((2, 1), (math.nan,), (math.nan,))
        self.assertEqual(self.trace, [((0, 1), True), ((0,), False), ((0,), True)])

    def test_near_tie_can_resolve_after_refresh(self):
        path = self.path((2, 1, 3), (math.nextafter(1, 2), 1), (2, 1), (3,))
        self.assertEqual(path.order, (1, 2, 0))
        self.assertEqual(path.rebases, {2: "uncertain minimum"})
        self.assertEqual(path.uncertain_ranks, ())

    def test_zero_ties_and_anchored_bands_keep_original_ids(self):
        # 101 is close to 100. Chaining through 101 would incorrectly admit ID 0.
        path = self.path(
            (102, 101, 100, 0, 0), (102, 101, 100, 0), (102, 101, 100),
            (102, 101, 100), (102, 100), (102,), tolerance=0.01,
        )
        self.assertEqual(path.order, (3, 4, 1, 2, 0))
        self.assertEqual(path.uncertain_ranks, (1, 3))
        self.assertEqual(path.rebases, {3: "uncertain minimum"})
        self.assertEqual(path.relative_tolerance, 0.01)

    def test_drift_uses_each_prefix_scale_including_zero(self):
        path = self.path((0, 1, 2), (3, 4), (1000,))
        self.assertEqual(path.drift(path.estimates), 0)
        self.assertEqual(path.drift((0, 0, 4, 1002)), 0.25)
        self.assertEqual(path.drift((0, 1, 3, 1003)), 1)

    def test_large_prefix_preserves_marginal_choice_and_overflow_stops(self):
        path = self.path((1e100, 2e100, 3e100), (2, 1), (3,))
        self.assertEqual(path.order, (0, 2, 1))
        with self.assertRaisesRegex(ValueError, "outside FP64 range"):
            self.path((1e308, 1e308), (1e308,))
