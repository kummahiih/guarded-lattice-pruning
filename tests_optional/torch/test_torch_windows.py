"""Run on CPU or set GLP_TEST_DEVICE to an approved CUDA device."""

import math
import os
import unittest
from fractions import Fraction
from itertools import combinations
from unittest.mock import patch

import torch

import guarded_lattice_pruning as glp
from guarded_lattice_pruning import _torch_windows as windows, torch_backend as backend
from guarded_lattice_pruning.filtration import _scaled_determinant
from guarded_lattice_pruning.geometry import coordinates
from guarded_lattice_pruning.gpu_memory import MemoryPolicy


DEVICE = torch.device(os.environ.get("GLP_TEST_DEVICE", "cpu"))
POLICY = backend.TorchPolicy(str(DEVICE), MemoryPolicy(free_gpu_bytes=1 << 30))
H_A = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
H_C = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))
H_F = tuple(row + (0,) * 6 for row in H_A) + tuple(
    tuple(30 if i == j else 0 for j in range(9)) for i in range(3, 9)
)
G_CONDITION = tuple(row + (0,) for row in H_A) + ((0, 0, 0, 1),)
G_TIE = ((4, 0, 0), (0, 4, 2), (0, 2, 8))
PAIRS = (
    ((1, 2, 3, 4, 5, 6), (Fraction(3, 2), 1, -1, 1, 1, 1)),
    tuple(tuple(1 + (i + 1) * (i == j) for j in range(6)) for i in range(6)),
    ((4, 1), (3, 0), (2, 5)),
)


def tensor(rows):
    return torch.tensor([list(map(float, row)) for row in rows], dtype=torch.float64, device=DEVICE)


def singletons(d):
    return tuple((i,) for i in range(d))


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)


class TorchWindowTests(unittest.TestCase):
    def test_all_subset_costs_against_full_determinant_ratios(self):
        cases = [
            (((1, 1, 1),), H_A, singletons(3), 3),
            (((1, 1, 1),), H_A, singletons(3), 2),
            (((1, 1, -1, 1),), H_C, singletons(4), 4),
            (((1, 1, 1, 1),), H_C, singletons(4), 2),
            (((1, 1, 1, 1),), G_CONDITION, singletons(4), 2),
            (((1, 1, 1),), G_TIE, singletons(3), 2),
            (*PAIRS, 2),
        ]
        rank_costs = windows._rank_costs
        for W, H, groups, size in cases:
            captured = []

            def observe(*args):
                result = rank_costs(*args)
                # The production reduction reuses this buffer in place.
                captured.append(result.clone())
                return result

            with self.subTest(H=H, size=size), patch.object(windows, "_rank_costs", observe):
                result = self.check_windows(W, H, size, groups=groups)
                static = result.static_order
                moment = tuple(tuple(map(Fraction, row)) for row in H)
                scales = tuple(sum(x * x for x in col) for col in zip(*W))

                def log_delta(labels):
                    cols = coordinates(groups, labels)
                    return math.log(_scaled_determinant(moment, scales, cols))

                # The fixtures fit in one batch per cardinality and size.
                full, tail = divmod(len(groups), size)
                for start, count, q in ((0, full, size), (full * size, int(bool(tail)), tail)):
                    if not count:
                        continue
                    for rank in range(1, q + 1):
                        costs = captured.pop(0).tolist()
                        self.assertEqual(len(costs), count)
                        for i, row in enumerate(costs):
                            offset = start + i * q
                            earlier = static[:offset]
                            labels = sorted(static[offset:offset + q])
                            expected = [
                                log_delta(earlier + mask) - log_delta(earlier)
                                for mask in combinations(labels, rank)
                            ]
                            close(row, expected)
                self.assertFalse(captured)

    def check_windows(self, W, H, size, *, groups=None, guard="two_pass", budgets=(), eta=0):
        groups = singletons(len(H)) if groups is None else groups
        metric = tuple(
            tuple(x + eta if i == j else x for j, x in enumerate(row))
            for i, row in enumerate(H)
        )
        order, _ = glp.window_order(W, metric, groups, size)
        exact = glp.plan(W, metric, groups, budgets, candidate=order, guard=guard)
        result = backend.plan(
            tensor(W), tensor(H), groups, budgets, window_size=size, policy=POLICY,
            guard=guard, damping=float(eta),
        )
        self.assertEqual(result.audit.device, DEVICE)
        self.assertEqual(result.audit.windows.window_size, size)
        self.assertEqual(result.static_order, exact.static_order)
        self.assertEqual(result.candidate_order, order)
        self.assertEqual(result.order, exact.order)
        close(result.candidate_losses, tuple(map(float, exact.candidate_losses)))
        close(result.losses, tuple(map(float, exact.losses)))
        for start in range(0, len(groups), size):
            stop = min(start + size, len(groups))
            self.assertCountEqual(result.candidate_order[:stop], result.static_order[:stop])
            self.assertEqual(result.candidate_losses[stop], result.static_losses[stop])
        return result

    def test_single_window_matches_exact_flag(self):
        for W, H in ((((1, 1, 1),), H_A), (((1, 1, -1, 1),), H_C), (((1, 1, 1, 1),), H_C)):
            with self.subTest(W=W):
                result = self.check_windows(W, H, len(H))
                self.assertEqual(result.candidate_order, glp.exact_flag(W, H, singletons(len(H)))[0])
                self.assertFalse(result.audit.windows.fallbacks)

    def test_size_one_and_noncontiguous_pairs_with_short_tail(self):
        W, H, groups = PAIRS
        trivial = self.check_windows(W, H, 1, groups=groups)
        self.assertEqual(trivial.candidate_order, trivial.static_order)
        self.assertEqual(len(trivial.audit.curves), 1)
        paired = self.check_windows(W, H, 2, groups=groups)
        self.assertEqual(paired.candidate_order, (1, 0, 2))
        self.assertEqual(paired.audit.windows.subsets, 4 + 2)

    def test_g_conditions_on_earlier_groups_with_the_same_damping(self):
        W = ((1, 1, 1, 1),)
        # Conditioning on (3, 0) changes the second window's (9, 3) to (11/4, 3).
        result = self.check_windows(W, G_CONDITION, 2)
        self.assertEqual(result.candidate_order, (3, 0, 2, 1))
        self.assertFalse(result.audit.windows.fallbacks)
        damped = self.check_windows(W, G_CONDITION, 2, eta=1)
        self.assertEqual(damped.candidate_order, (3, 0, 1, 2))

    def test_g_original_id_tie_and_full_layer_guard(self):
        for guard in ("segment", "two_pass"):
            with self.subTest(guard=guard):
                result = self.check_windows(((1, 1, 1),), G_TIE, 2, guard=guard)
                self.assertEqual(result.static_order, (1, 0, 2))
                self.assertEqual(result.candidate_order, (0, 1, 2))
                self.assertFalse(result.audit.windows.fallbacks)
                self.assertEqual(result.order, result.static_order)
                close(result.candidate_losses[1], 4.0)
                close(result.losses[1], 3.5)

    def test_zero_column_falls_back_locally_and_still_conditions_later_groups(self):
        result = self.check_windows(((1, 1, 1, 0),), G_CONDITION, 2)
        self.assertEqual(set(result.audit.windows.fallbacks), {0})
        self.assertTrue(result.audit.windows.fallbacks[0])
        self.assertEqual(result.candidate_order, (3, 0, 2, 1))

    def test_column_logs_survive_overflow_and_underflow_of_naive_squares(self):
        W = tensor(((1e-200, -2e200, 0), (2e-200, 1e200, 0)))
        for rows in (1, 2):
            logs = windows._column_logs(W, rows).tolist()
            close(logs[0], math.log(5) + 2 * math.log(1e-200))
            close(logs[1], math.log(5) + 2 * math.log(1e200))
            self.assertEqual(logs[2], -math.inf)

    def test_f_restricted_proposal_and_both_guards(self):
        for guard, expected in (("two_pass", 38 / 9), ("segment", 23.0)):
            with self.subTest(guard=guard):
                result = self.check_windows(((1,) * 9,), H_F, 3, guard=guard, budgets=(2,))
                self.assertEqual(result.candidate_order, (1, 0, 2) + tuple(range(3, 9)))
                self.assertEqual(result.audit.windows.subsets, 3 * 8)
                self.assertFalse(getattr(result, "exposed_masks", ()))
                close(result.losses[2], expected)
                close(result.fits[2].optimized_loss, expected)

    def test_host_staged_and_resident_calibration_have_the_same_objective(self):
        rows = ((1, 0, 2),) * 2 + ((1, 0, 1), (1, 0, 0)) + ((0, 1, 0),) * 3
        host = torch.tensor(rows, device="cpu", dtype=torch.float32)
        staged = POLICY._replace(stage_from_cpu=DEVICE.type == "cuda", chunk_rows=2)
        for inputs, policy in ((host, staged), (host.to(DEVICE), POLICY)):
            with self.subTest(source=inputs.device):
                moment = backend.calibration_moment([inputs], policy=policy)
                self.assertEqual(moment.raw.device, DEVICE)
                result = backend.plan(
                    tensor(((1, 1, 1),)), moment.raw, singletons(3), (2,),
                    window_size=3, policy=policy,
                )
                self.assertEqual(result.candidate_order, (1, 0, 2))
                close(result.losses, (0.0, 11 / 63, 38 / 63, 26 / 7))
                close(result.fits[2].raw_loss, 38 / 63)

    def test_invalid_sizes_and_conflicting_challengers(self):
        args = tensor(((1, 1, 1),)), tensor(H_A), singletons(3), ()
        for size in (-1, 0, 9):
            with self.subTest(size=size), self.assertRaises(ValueError):
                backend.plan(*args, policy=POLICY, window_size=size)
        for size in (True, False, 2.0, "2"):
            with self.subTest(size=size), self.assertRaises(TypeError):
                backend.plan(*args, policy=POLICY, window_size=size)
        with self.assertRaises(ValueError):
            backend.plan(*args, policy=POLICY, window_size=2, candidate=(1, 0, 2))
        with self.assertRaises(ValueError):
            backend.plan(*args, policy=POLICY._replace(window_batch=0), window_size=2)

    def test_batch_bound_counts_and_one_compact_window_read(self):
        # Two full eight-group windows and one singleton. The first
        # cardinality batches 16 different singleton matrices together.
        n = 17
        W = torch.ones((1, n), dtype=torch.float64, device=DEVICE)
        H = torch.eye(n, dtype=W.dtype, device=DEVICE)
        cholesky, summarize = torch.linalg.cholesky_ex, windows._summaries
        read = backend._read
        for limit in (7, 16):
            shapes, transfers = [], []

            def observe(matrix, **kwargs):
                shapes.append(tuple(matrix.shape))
                return cholesky(matrix, **kwargs)

            def record(values):
                transfers.append(tuple(values.shape))
                return read(values)

            def checked_summary(*args):
                with patch.object(backend, "_read", record):
                    return summarize(*args)

            with (
                self.subTest(limit=limit),
                patch.object(torch.linalg, "cholesky_ex", observe),
                patch.object(windows, "_summaries", checked_summary),
            ):
                result = backend.plan(
                    W, H, singletons(n), (), window_size=8,
                    policy=POLICY._replace(window_batch=limit),
                )
                audit = result.audit.windows
                self.assertEqual(result.candidate_order, tuple(range(n)))
                self.assertEqual(transfers, [(n, 4)])
                self.assertEqual(shapes.count((n, n)), 3)  # scores, static curve, forward
                batches = [shape for shape in shapes if len(shape) == 3]
                self.assertEqual(audit.subsets, 2 * 256 + 2)
                self.assertEqual(sum(shape[0] for shape in batches), audit.subsets - 3)
                self.assertEqual(max(shape[0] for shape in batches), limit)
                self.assertEqual(audit.max_batch, limit)
                self.assertEqual(audit.plan.rhs_width, limit)
                self.assertIn((limit, 1, 1), batches)

    def test_failed_nonwinning_subset_invalidates_only_its_window(self):
        cholesky = torch.linalg.cholesky_ex

        def fail_one(matrix, **kwargs):
            factor, info = cholesky(matrix, **kwargs)
            if matrix.shape == (9, 1, 1):
                info[2].fill_(1)  # Third singleton in A has cost 9, above the minimum 3.
            return factor, info

        with patch.object(torch.linalg, "cholesky_ex", fail_one):
            result = backend.plan(
                tensor(((1,) * 9,)), tensor(H_F), singletons(9), (2,),
                window_size=3, policy=POLICY,
            )
        self.assertEqual(set(result.audit.windows.fallbacks), {0})
        self.assertIn("failed subset", result.audit.windows.fallbacks[0])
        self.assertEqual(result.candidate_order, result.static_order)
        close(result.fits[2].optimized_loss, 23.0)

    def test_unresolved_minimum_keeps_static_order(self):
        H = tensor(G_TIE)
        H[1, 1].add_(2.0**-44)
        result = backend.plan(
            tensor(((1, 1, 1),)), H, singletons(3), (), window_size=2, policy=POLICY,
        )
        self.assertEqual(result.candidate_order, (1, 0, 2))
        self.assertIn("unresolved", result.audit.windows.fallbacks[0])

    def test_failed_forward_factor_keeps_validated_static_curve(self):
        original = backend._checked_factor

        def fail_forward(matrix, tolerance):
            # The forward A permutation is (0, 2, 1), distinct from both
            # the original moment and the reversed static curve permutation.
            if torch.equal(matrix.diagonal(), tensor(((4, 9, 3),))[0]):
                raise ValueError("unreliable forward pivot")
            return original(matrix, tolerance)

        with patch.object(backend, "_checked_factor", fail_forward):
            result = backend.plan(
                tensor(((1, 1, 1),)), tensor(H_A), singletons(3), (),
                window_size=2, policy=POLICY,
            )
        self.assertEqual(result.order, result.static_order)
        self.assertIn("unreliable forward pivot", result.fallback_reason)
        self.assertEqual(set(result.audit.windows.fallbacks), {0, 1})
        self.assertEqual(result.audit.windows.subsets, 0)
