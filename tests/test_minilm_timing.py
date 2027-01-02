"""Synthetic process traces, with no launches or wall-clock measurements."""

import unittest

from guarded_lattice_pruning._minilm_timing import TimingRun, paired_order, summarize_timing
from guarded_lattice_pruning.minilm_preflight import Measurement


CASES = (("original", 1536), ("static", 920), ("windows", 920), ("reversal", 920))
RUN = TimingRun(1.0, (0.2,) * 100, 1 << 30)


class MiniLMTimingTests(unittest.TestCase):
    def test_seeded_paired_rounds_cover_each_condition_once(self):
        order = paired_order(CASES)
        self.assertEqual(order, paired_order(CASES))
        self.assertEqual(order[0], CASES[::-1])
        self.assertEqual(len(order), 5)
        self.assertGreater(len(set(order)), 1)
        for row in order:
            self.assertCountEqual(row, CASES)
        for keys in ((), CASES * 2, (("static", True),)):
            with self.assertRaises(ValueError):
                paired_order(keys)

    def test_reject_setting_drift(self):
        for change in (dict(processes=1), dict(order_seed=12), dict(warmups=0),
                       dict(repetitions=100.0), dict(batch_size=True)):
            settings = Measurement(**change)
            with self.assertRaises(ValueError):
                paired_order(CASES, settings)
            with self.assertRaises(ValueError):
                summarize_timing((RUN,) * 5, settings)

    def test_pool_latencies_keep_cold_start_and_pairing_separate(self):
        runs = tuple(TimingRun(5-i, tuple((100*i+j)/1000 for j in range(1, 101)), (i+1) << 30)
                     for i in range(5))
        summary = summarize_timing(runs, original=(RUN,) * 5)
        self.assertEqual(summary.cold_seconds, 3)
        self.assertAlmostEqual(summary.p50_seconds, 0.2505)
        self.assertAlmostEqual(summary.p95_seconds, 0.47505)
        self.assertAlmostEqual(summary.throughput, 1 / 0.2505)
        self.assertEqual(summary.peak_rss_bytes, 5 << 30)
        expected = (-0.1495, -0.0495, 0.0505, 0.1505, 0.2505)
        for actual, delta in zip(summary.paired_deltas, expected, strict=True):
            self.assertAlmostEqual(actual, delta)
        self.assertEqual(summarize_timing(runs).paired_deltas, ())

    def test_reject_incomplete_nonfinite_and_over_limit_traces_on_either_side(self):
        good = (RUN,) * 5
        bad = [RUN._replace(latencies=RUN.latencies[:-1]), RUN._replace(cold_seconds=890),
               RUN._replace(peak_rss_bytes=True), RUN._replace(peak_rss_bytes=(6 << 30) + 1)]
        for value in (0, -1, True, float("inf"), float("nan")):
            bad.append(RUN._replace(cold_seconds=value))
            bad.append(RUN._replace(latencies=RUN.latencies[:-1] + (value,)))
        for runs in [good[:-1], good + (RUN,)] + [good[:-1] + (run,) for run in bad]:
            with self.assertRaises(ValueError):
                summarize_timing(runs)
            with self.assertRaises(ValueError):
                summarize_timing(good, original=runs)
