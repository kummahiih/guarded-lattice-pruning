"""Plan optional numerical work without importing an array backend."""

import unittest

from guarded_lattice_pruning._fp64_plan import check_workspace, plan_sweeps, score_tiles


class FP64PlanTests(unittest.TestCase):
    def test_scoring_tiles_never_request_the_entire_inverse(self):
        for n, b in ((1, 4), (2, 1), (34, 2), (3, 65)):
            groups = tuple(tuple(range(i, n * b, n)) for i in range(n))
            tiles = tuple(score_tiles(groups))
            if n == 1:
                self.assertEqual(tiles, ())
                continue
            self.assertEqual(tuple(g for tile in tiles for g in tile), groups)
            for tile in tiles:
                self.assertLess(len(tile), n)
                self.assertLessEqual(len(tile) * b, max(64, b))

    def test_distinct_orders_and_requested_fit_storage(self):
        groups = ((0, 3), (1, 4), (2, 5))
        shape = (2, 6)
        order = (1, 0, 2)
        other = (2, 0, 1)
        base = check_workspace(shape, groups, 1 << 20)
        # One more curve with three labels and four losses. Each order
        # keeps four IDs and two rows of four weights at rank one.
        cap = base + 8 * (3 + 4 + 2 * (4 + 2 * 4))
        orders = (order, other, list(order))
        requests = (3, 1, 1)
        plan = plan_sweeps(shape, groups, iter(orders), iter(requests), cap)
        self.assertEqual(plan, ((order, other, order), (1, 3), cap))
        with self.assertRaises(MemoryError):
            plan_sweeps(shape, groups, orders, requests, cap - 1)

    def test_invalid_caps_and_requests(self):
        groups = ((1,), (0,))
        for cap, error in ((0, MemoryError), (-1, ValueError), (True, TypeError)):
            with self.assertRaises(error):
                check_workspace((3, 2), groups, cap)
        for orders, budgets in (((), ()), (((1, 0), (1, 1)), ()), (((0, 1),), (3,))):
            with self.assertRaises(ValueError):
                plan_sweeps((3, 2), groups, orders, budgets, 1 << 20)

    def test_large_layer_rejected_without_allocating_matrices(self):
        groups = tuple((i,) for i in range(12288))
        with self.assertRaises(MemoryError):
            check_workspace((4096, len(groups)), groups, 1 << 30)
