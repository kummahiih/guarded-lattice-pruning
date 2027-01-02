"""Portable reporting checks. No devices, timed trials or mocked CUDA runs."""

import math
import unittest

from guarded_lattice_pruning._benchmark_report import Sample, paired, summarize, time_gate


class BenchmarkReportTests(unittest.TestCase):
    def test_seconds_and_events_keep_distinct_units_and_exclude_cold(self):
        cpu = [Sample(x) for x in (.9, .010, .020, .080)]
        gpu = [Sample(s, event, a, r) for s, event, a, r in (
            (.4, 381, 4096, 8192), (.005, 4, 2000, 9000),
            (.020, 19, 3000, 8500), (.010, 8, 1024, 4096),
        )]
        result = paired(cpu, gpu)
        self.assertEqual(result["cpu_ms"], [900, 10, 20, 80])
        self.assertEqual(result["cuda_ms"], [400, 5, 20, 10])
        self.assertEqual(result["event_ms"], [381, 4, 19, 8])
        self.assertEqual(result["median_ms"], [20, 10, 8])
        self.assertEqual(result["warm_pairs"], 3)
        self.assertIsNone(result["p95_ms"])
        self.assertEqual(result["allocated_bytes"], 4096)
        self.assertEqual(result["reserved_bytes"], 9000)

    def test_ratio_uses_repetition_pairs_before_aggregation(self):
        result = paired([Sample(x) for x in (100, 1, 2, 12)],
                        [Sample(x, 1) for x in (1, 1, 4, 2)])
        # Median of (1, .5, 6). Choose a different pairing with the same medians.
        self.assertEqual(result["cpu_over_cuda"], 1)
        other = paired([Sample(x) for x in (100, 1, 2, 12)],
                       [Sample(x, 1) for x in (1, 2, 1, 4)])
        self.assertEqual(other["cpu_over_cuda"], 2)

    def test_nearest_rank_p95_and_missing_memory_are_explicit(self):
        cpu = [Sample(i) for i in range(21, 0, -1)]
        gpu = [Sample(i, i / 2, 42, None) for i in range(21, 0, -1)]
        result = paired(cpu, gpu)
        self.assertEqual(result["p95_ms"], [19000, 19000, 9.5])
        self.assertIsNone(result["reserved_bytes"])
        self.assertEqual(result["allocated_bytes"], 42)

    def test_missing_pairs_and_invalid_samples_cannot_produce_a_ratio(self):
        ok = Sample(1, 1)
        for a, b in (([], []), ([ok], [ok]), ([ok], [ok, ok]),
                     ([ok, ok], [ok, Sample(1)]), ([ok, ok], [ok, Sample(0, 1)]),
                     ([ok, Sample(math.nan)], [ok, ok]), ([ok, ok], [ok, Sample(1, math.inf)])):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                paired(a, b)

    def test_failed_or_declined_cases_cannot_win(self):
        rows = [dict(status="declined", reason="insufficient memory"),
                dict(status="failed", reason="loss mismatch", cpu_over_cuda=4)]
        self.assertEqual(summarize(rows), dict(cpu=0, cuda=0, tied=0, failed=1, declined=1))
        rows.extend(dict(status="measured", cpu_over_cuda=r) for r in (.5, 2, 3, 1))
        self.assertEqual(summarize(rows), dict(cpu=1, cuda=2, tied=1, failed=1, declined=1))
        with self.assertRaises(ValueError):
            summarize([dict(status="estimated")])

    def test_large_shapes_need_a_complete_smaller_run_and_time_headroom(self):
        self.assertIsNone(time_gate(4096, None, 60))
        self.assertIn("no complete", time_gate(11008, None, 600))
        self.assertIn("405.0", time_gate(12288, 10, 400))
        self.assertIsNone(time_gate(12288, 10, 406))
        self.assertIn("exhausted", time_gate(768, None, 0))
