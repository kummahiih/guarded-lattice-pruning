import unittest

from guarded_lattice_pruning._benchmark_memory import preflight


GiB = 1 << 30


class BenchmarkMemoryTests(unittest.TestCase):
    def test_large_case_counts_both_fits_and_fp32_copies(self):
        plan = preflight(12288, 4096, free_gpu=12 * GiB, available_host=24 * GiB)
        self.assertEqual(plan.reasons, ())
        square, weights = 8 * 12288**2, 8 * 12288 * 4096
        fits = 8 * (9216 + 6144) * 4096
        # Two moments, gather, factor, weights, two exports and FP32 copies.
        layer = 4 * square + weights + fits + (square + weights) // 2
        self.assertGreater(plan.gpu_bytes, layer + 2 * GiB)
        self.assertGreater(plan.host_bytes, layer + 2 * fits + 2 * GiB)

    def test_reserves_and_caps_are_independent_and_do_not_resize_work(self):
        plan = preflight(4096, 1024, free_gpu=12 * GiB, available_host=24 * GiB)
        limits = dict(gpu_cap=plan.gpu_bytes, free_gpu=plan.gpu_bytes + GiB,
                      host_cap=plan.host_bytes, available_host=plan.host_bytes + 2 * GiB)
        self.assertEqual(preflight(4096, 1024, **limits), plan)
        for field, reason in (
            ("gpu_cap", "GPU process cap"), ("free_gpu", "GPU free"),
            ("host_cap", "host process cap"), ("available_host", "host available"),
        ):
            with self.subTest(field=field):
                short = limits | {field: limits[field] - 1}
                refused = preflight(4096, 1024, **short)
                self.assertEqual(refused[:2], plan[:2])
                self.assertEqual(len(refused.reasons), 1)
                self.assertIn(reason, refused.reasons[0])

    def test_busy_desktop_declines_large_case_before_allocating(self):
        limits = dict(free_gpu=6 * GiB, available_host=9 * GiB)
        self.assertFalse(preflight(768, 256, **limits).reasons)
        refused = preflight(12288, 4096, **limits)
        self.assertEqual(len(refused.reasons), 2)
        self.assertIn("GPU free", refused.reasons[0])
        self.assertIn("host available", refused.reasons[1])

    def test_invalid_snapshots_and_partial_groups(self):
        with self.assertRaises(TypeError):
            preflight(768, 256, free_gpu=True, available_host=0)
        with self.assertRaises(ValueError):
            preflight(768, 256, free_gpu=0, available_host=-1)
        with self.assertRaises(ValueError):
            preflight(769, 256, free_gpu=0, available_host=0)
