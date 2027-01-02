"""Run on CPU or set GLP_TEST_DEVICE to an approved CUDA device."""

import os
import unittest
from contextlib import ExitStack
from fractions import Fraction
from unittest.mock import patch

import torch

from guarded_lattice_pruning import static_order, torch_backend as backend
from guarded_lattice_pruning.gpu_memory import MemoryPolicy


DEVICE = torch.device(os.environ.get("GLP_TEST_DEVICE", "cpu"))
POLICY = backend.TorchPolicy(str(DEVICE), MemoryPolicy(free_gpu_bytes=1 << 30))
H_A = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
H_B = ((2, 1), (1, 2))
H_C = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))
PAIRS = ((2, 0), (3, 1))
H_E = (
    (6, 5, 2, 0, 0), (5, 16, 12, 0, 0), (2, 12, 16, 0, 0),
    (0, 0, 0, 24, 24), (0, 0, 0, 24, 32),
)

# Five coupled groups leave a short final tile at four RHS columns.
MULTI = (tuple(range(10)), tuple(i % 3 - 1 for i in range(10)))
DENSE = tuple(tuple(1 + (i == j) for j in range(10)) for i in range(10))
GROUPS = ((9, 0), (1, 4), (2, 6), (7, 3), (8, 5))


def tensor(rows):
    return torch.tensor([list(map(float, row)) for row in rows], dtype=torch.float64, device=DEVICE)


class TorchScoreTests(unittest.TestCase):
    def check_scores(self, W, H, groups, policy=POLICY):
        order, scores = static_order(W, H, groups)
        result = backend.shared_static_order(tensor(W), tensor(H), groups, policy=policy)
        self.assertEqual(result.order, order)
        self.assertIsInstance(result.scores, tuple)
        self.assertTrue(all(type(x) is float for x in result.scores))
        torch.testing.assert_close(result.scores, tuple(map(float, scores)), rtol=1e-9, atol=1e-11)
        self.assertEqual(result.audit.device, DEVICE)
        self.assertEqual(result.audit.dtype, torch.float64)
        self.assertEqual(result.audit.rechecks, 0)
        return result

    def test_singletons_against_exact_refits(self):
        H_D = tuple(tuple(Fraction(x, 7) for x in row) for row in H_A)
        H_F = tuple(row + (0,) * 6 for row in H_A) + tuple(
            tuple(30 if i == j else 0 for j in range(9)) for i in range(3, 9)
        )
        for name, W, H in (
            ("A", ((1, 1, 1),), H_A),
            ("D", ((1, 1, 1),), H_D),
            ("E", ((1, 1, -1, 1, 1),), H_E),
            ("F", ((1,) * 9,), H_F),
            ("zero regressor", ((0, 1),), H_B),
        ):
            with self.subTest(fixture=name):
                self.check_scores(W, H, tuple((i,) for i in range(len(H))))

    def test_b_joint_deletion_and_reversed_label_tie(self):
        W = ((1, 1),)
        scalar = self.check_scores(W, H_B, ((1,), (0,)))
        self.assertAlmostEqual(sum(scalar.scores), 3)
        self.assertEqual(scalar.audit.uncertain_groups, ((0, 1),))
        joint = self.check_scores(W, H_B, ((1, 0),))
        self.assertAlmostEqual(joint.scores[0], 6)

    def test_complete_deletion_tiles_outputs_without_precision_solves(self):
        groups = (tuple(reversed(range(10))),)
        with patch.object(backend, "_score_tile") as tile:
            result = self.check_scores(MULTI, DENSE, groups, POLICY._replace(rhs_width=1))
        tile.assert_not_called()
        self.assertEqual(result.audit.plan.rhs_width, 1)

    def test_close_distinct_scores_are_reported(self):
        result = backend.shared_static_order(
            tensor(((1 + 2.0**-49, 1),)), tensor(((1, 0), (0, 1))), ((0,), (1,)), policy=POLICY,
        )
        self.assertGreater(result.scores[0], result.scores[1])
        self.assertEqual(result.order, (0, 1))
        self.assertEqual(result.audit.uncertain_groups, ((0, 1),))

    def test_exact_zero_groups_and_out_of_range_scores(self):
        H = torch.eye(4, device=DEVICE, dtype=torch.float64)
        for groups in (((0,), (1,), (2,), (3,)), PAIRS, ((0, 1, 2, 3),)):
            zero = backend.shared_static_order(tensor(((0, 0, 0, 0),)), H, groups, policy=POLICY)
            self.assertEqual(zero.scores, (0.0,) * len(groups))
            for value in (1e-200, 1e200):
                with self.subTest(groups=groups, value=value), self.assertRaises(ValueError):
                    W = tensor(((0, 0, value, 0),))
                    backend.shared_static_order(W, H, groups, policy=POLICY)

    def test_c_noncontiguous_pairs_and_singletons(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                W = ((1, 1, sign, 1),)
                self.check_scores(W, H_C, tuple((i,) for i in range(4)))
                self.check_scores(W, H_C, PAIRS)

    def test_multi_output_tiles_and_label_permutation(self):
        for width in (2, 4, 10):
            for groups in (GROUPS, GROUPS[::-1]):
                with self.subTest(width=width, groups=groups):
                    policy = POLICY._replace(rhs_width=width)
                    result = self.check_scores(MULTI, DENSE, groups, policy)
                    self.assertEqual(result.audit.plan.rhs_width, min(width, 8))
                    self.assertEqual(result.audit.uncertain_groups, ())

    def test_single_full_factor_and_bounded_batched_solves(self):
        with (
            patch.object(torch.linalg, "cholesky_ex", wraps=torch.linalg.cholesky_ex) as factor,
            patch.object(torch.linalg, "solve_triangular", wraps=torch.linalg.solve_triangular) as solve,
            patch.object(backend, "refit") as refit,
            patch.object(torch.linalg, "inv") as inv,
            patch.object(torch, "inverse") as inverse,
            patch.object(torch, "cholesky_inverse") as chol_inv,
        ):
            self.check_scores(MULTI, DENSE, GROUPS, POLICY._replace(rhs_width=4))
        for forbidden in (refit, inv, inverse, chol_inv):
            forbidden.assert_not_called()
        matrices = [call.args[0] for call in factor.call_args_list]
        self.assertEqual([a.shape for a in matrices if a.ndim == 2], [(10, 10)])
        self.assertEqual([len(a) for a in matrices if a.ndim == 3], [2, 2, 1])
        # Ignore the full factor's one-column condition probes.
        rhs = [call.args[1] for call in solve.call_args_list]
        self.assertEqual([b.size(1) for b in rhs if b.ndim == 2 and b.size(1) > 1], [4, 4, 2])
        self.assertTrue(any(b.ndim == 3 and len(b) == 2 for b in rhs))

    def test_host_reads_do_not_scale_with_groups_or_tiles(self):
        def reads(W, H, groups):
            calls = []
            transfers = []
            with ExitStack() as stack:
                for name in ("item", "__bool__", "__float__", "tolist", "cpu"):
                    original = getattr(torch.Tensor, name)

                    def observe(self, *args, method=original, **kwargs):
                        calls.append(method.__name__)
                        if method.__name__ == "tolist":
                            transfers.append(tuple(self.shape))
                        return method(self, *args, **kwargs)

                    stack.enter_context(patch.object(torch.Tensor, name, observe))
                backend.shared_static_order(W, H, groups, policy=POLICY._replace(rhs_width=2))
            # The full factor has a fixed two-value pivot and condition read.
            self.assertEqual(transfers, [(2,), (len(groups),)])
            return calls

        small = reads(tensor(((1, 1, 1, 1),)), tensor(H_C), PAIRS)
        large = reads(tensor(MULTI), tensor(DENSE), GROUPS)
        self.assertCountEqual(small, large)
        singles = reads(tensor(MULTI), tensor(DENSE), tuple((i,) for i in range(10)))
        self.assertCountEqual(small, singles)

    def test_invalid_partitions_and_inputs(self):
        W, H = tensor(((1, 1, 1, 1),)), tensor(H_C)
        for groups in ((), ((0, 1),), ((0, 1), (1, 3)), ((0,), (1, 2, 3)), ((0, 1), (2, 4))):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                backend.shared_static_order(W, H, groups, policy=POLICY)
        with self.assertRaises(TypeError):
            backend.shared_static_order(W, H, ((0, True), (2, 3)), policy=POLICY)
        other = torch.empty(H.shape, device="meta", dtype=torch.float64)
        for w, h in (
            (W.float(), H), (W[0], H), (W, H[:2]), (W, other), (W * float("inf"), H),
            (W, H * float("nan")), (W, H.tril()), (W, -H),
        ):
            with self.assertRaises(ValueError):
                backend.shared_static_order(w, h, PAIRS, policy=POLICY)

    def test_memory_refusal_before_factorization(self):
        low = POLICY.memory._replace(host_cap_bytes=1, gpu_cap_bytes=1)
        with patch.object(torch.linalg, "cholesky_ex") as factor, self.assertRaises(MemoryError):
            backend.shared_static_order(
                tensor(MULTI), tensor(DENSE), GROUPS, policy=POLICY._replace(memory=low),
            )
        factor.assert_not_called()

    def test_failed_block_status_and_unreliable_block_solutions(self):
        cholesky = torch.linalg.cholesky_ex
        solve = torch.linalg.solve_triangular

        def failed(*args, **kwargs):
            factor, info = cholesky(*args, **kwargs)
            if factor.ndim == 3:
                info[-1].fill_(1)
            return factor, info

        def incorrect(*args, **kwargs):
            result = solve(*args, **kwargs)
            if result.ndim == 3:
                result[-1].mul_(scale)
            return result

        W, H = tensor(MULTI), tensor(DENSE)
        with patch.object(torch.linalg, "cholesky_ex", failed), self.assertRaises(ValueError):
            backend.shared_static_order(W, H, GROUPS, policy=POLICY)
        for scale in (float("nan"), 1.01):
            with (
                self.subTest(scale=scale),
                patch.object(torch.linalg, "solve_triangular", incorrect),
                self.assertRaises(ValueError),
            ):
                backend.shared_static_order(W, H, GROUPS, policy=POLICY)
