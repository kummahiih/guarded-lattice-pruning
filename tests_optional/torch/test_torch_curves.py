"""Run on CPU or set GLP_TEST_DEVICE to an approved CUDA device."""

import os
import unittest
from contextlib import ExitStack
from fractions import Fraction
from itertools import permutations
from unittest.mock import patch

import torch

from guarded_lattice_pruning import sweep_losses, torch_backend as backend
from guarded_lattice_pruning.gpu_memory import MemoryPolicy


DEVICE = torch.device(os.environ.get("GLP_TEST_DEVICE", "cpu"))
POLICY = backend.TorchPolicy(str(DEVICE), MemoryPolicy(free_gpu_bytes=1 << 30))
H_A = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
H_C = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))
H_E = (
    (6, 5, 2, 0, 0), (5, 16, 12, 0, 0), (2, 12, 16, 0, 0),
    (0, 0, 0, 24, 24), (0, 0, 0, 24, 32),
)
PAIRS = ((2, 0), (3, 1))
MULTI = (
    (1, 0, 0, 0), (Fraction(1, 2), 1, 0, 0), (1, 1, -1, 1), (0, 0, 0, 0), (0, 3, 2, 1),
)


def tensor(rows):
    return torch.tensor([list(map(float, row)) for row in rows], dtype=torch.float64, device=DEVICE)


def singletons(d):
    return tuple((i,) for i in range(d))


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)


class TorchCurveTests(unittest.TestCase):
    def check_curve(self, weights, raw, groups, order, eta=Fraction(0)):
        metric = tuple(
            tuple(x + eta if i == j else x for j, x in enumerate(row))
            for i, row in enumerate(raw)
        )
        exact = sweep_losses(weights, metric, groups, order)
        W, H, effective = tensor(weights), tensor(raw), tensor(metric)
        result = backend.sweep_losses(W, effective, groups, order, policy=POLICY)
        self.assertEqual(result.order, order)
        losses, audit = result.losses, result.audit
        self.assertIsInstance(losses, tuple)
        self.assertTrue(all(type(x) is float for x in losses))
        self.assertEqual(losses[0], 0.0)
        close(losses, tuple(map(float, exact)))
        close(losses[-1], ((W @ effective) * W).sum().item())
        self.assertEqual(audit.device, DEVICE)
        self.assertEqual(audit.dtype, torch.float64)
        self.assertGreater(audit.rcond, 0)
        self.assertLessEqual(audit.max_relative_drop, audit.relative_tolerance)
        for rank, loss in enumerate(losses):
            with self.subTest(rank=rank):
                if rank:
                    prior = losses[rank - 1]
                    self.assertLessEqual(prior - loss, prior * audit.relative_tolerance)
                deleted = tuple(i for label in order[:rank] for i in groups[label])
                fit = backend.refit(W, H, deleted, policy=POLICY, damping=float(eta))
                close(loss, fit.optimized_loss)
        return losses

    def test_every_permutation_of_a_and_both_signs_of_c(self):
        for W, H in ((((1, 1, 1),), H_A), (((1, 1, -1, 1),), H_C), (((1, 1, 1, 1),), H_C)):
            for order in permutations(range(len(H))):
                with self.subTest(W=W, order=order):
                    self.check_curve(W, H, singletons(len(H)), order)

    def test_e_static_greedy_and_flag(self):
        for order in ((0, 1, 3, 2, 4), (0, 3, 2, 1, 4), (0, 1, 2, 3, 4)):
            with self.subTest(order=order):
                self.check_curve(((1, 1, -1, 1, 1),), H_E, singletons(5), order)

    def test_noncontiguous_groups_and_complete_deletion(self):
        for sign, first, total in ((-1, 2, 18), (1, 6, 22)):
            W = ((1, 1, sign, 1),)
            for order, loss in (((0, 1), first), ((1, 0), 16)):
                with self.subTest(sign=sign, order=order):
                    values = self.check_curve(W, H_C, PAIRS, order)
                    close(values, (0.0, float(loss), float(total)))
        self.check_curve(((1, 1),), ((2, 1), (1, 2)), ((1, 0),), (0,))

    def test_damping_applied_once_with_multiple_outputs(self):
        damped = self.check_curve(MULTI, H_C, PAIRS, (1, 0), Fraction(1, 4))
        raw = self.check_curve(MULTI, H_C, PAIRS, (1, 0))
        self.assertGreater(damped[1], raw[1])

    def test_identity_ties_zero_regressor_and_small_tail(self):
        H = tuple(tuple(int(i == j) for j in range(4)) for i in range(4))
        for order in ((2, 1, 0, 3), (2, 0, 1, 3)):
            values = self.check_curve(((1, 1, 0, 1),), H, singletons(4), order)
            self.assertEqual(values, (0.0, 0.0, 1.0, 2.0, 3.0))
        # A total minus retained-energy calculation rounds this unit loss to zero.
        values = self.check_curve(((1, 2**30),), ((1, 0), (0, 1)), singletons(2), (0, 1))
        self.assertEqual(values[1], 1.0)

    def test_output_tiles_preserve_strided_inputs_and_autocast(self):
        W = tensor(MULTI).T.contiguous().T.requires_grad_()
        H = tensor(H_C).T.requires_grad_()
        expected = tuple(map(float, sweep_losses(MULTI, H_C, PAIRS, (0, 1))))
        for width in (1, 2, 5):
            with self.subTest(width=width), torch.autocast(DEVICE.type):
                result = backend.sweep_losses(
                    W, H, PAIRS, (0, 1), policy=POLICY._replace(rhs_width=width),
                )
                self.assertEqual(result.audit.plan.rhs_width, width)
                self.assertTrue(torch.is_autocast_enabled(DEVICE.type))
                close(result.losses, expected)
        torch.testing.assert_close(W, tensor(MULTI), rtol=0, atol=0)
        torch.testing.assert_close(H, tensor(H_C), rtol=0, atol=0)

    def test_one_factor_in_reversed_group_order_and_no_fits(self):
        with (
            patch.object(torch.linalg, "cholesky_ex", wraps=torch.linalg.cholesky_ex) as factor,
            patch.object(torch, "mm", wraps=torch.mm) as product,
            patch.object(backend, "refit") as refit,
            patch.object(backend, "_fit_tile") as fit_tile,
        ):
            backend.sweep_losses(
                tensor(MULTI), tensor(H_C), PAIRS, (0, 1), policy=POLICY._replace(rhs_width=2),
            )
        factor.assert_called_once()
        self.assertEqual([call.args[0].shape for call in product.call_args_list],
                         [(2, 4), (2, 4), (1, 4)])
        # Reverse group labels, preserving the coordinate order within each pair.
        ids = (3, 1, 2, 0)
        expected = tensor([[H_C[i][j] for j in ids] for i in ids])
        close(factor.call_args.args[0], expected)
        refit.assert_not_called()
        fit_tile.assert_not_called()

    def test_one_sweep_per_distinct_order(self):
        W, H = tensor(((1, 1, 1),)), tensor(H_A)
        first, second = (0, 2, 1), (1, 0, 2)
        with patch.object(torch.linalg, "cholesky_ex", wraps=torch.linalg.cholesky_ex) as factor:
            a, b, repeated = backend.sweep_orders(
                W, H, singletons(3), (first, second, list(first)), policy=POLICY,
            )
        self.assertIs(a, repeated)
        self.assertEqual(factor.call_count, 2)
        self.assertEqual(a.audit.factorizations + b.audit.factorizations, 2)
        close(a.losses, (0.0, 11 / 9, 23.0, 26.0))
        close(b.losses, (0.0, 3.0, 38 / 9, 26.0))
        # A second order retains only its compact host curve.
        one = backend.sweep_losses(W, H, singletons(3), first, policy=POLICY)
        self.assertEqual(a.audit.plan.host_bytes - one.audit.plan.host_bytes, 4 * 8)
        with self.assertRaises(ValueError):
            backend.sweep_orders(W, H, singletons(3), (), policy=POLICY)

    def test_streamed_refit_accounts_for_recomputation(self):
        W, H = tensor(MULTI), tensor(H_C)
        for damping, extra in ((0.0, 1), (0.25, 2)):
            effective = H.clone()
            effective.diagonal().add_(damping)
            with (
                self.subTest(damping=damping),
                patch.object(torch.linalg, "cholesky_ex", wraps=torch.linalg.cholesky_ex) as factor,
            ):
                curve = backend.sweep_losses(W, effective, PAIRS, (1, 0), policy=POLICY)
                self.assertEqual(factor.call_count, 1)
                fit = backend.refit(W, H, PAIRS[1], policy=POLICY, damping=damping)
                self.assertEqual(fit.audit.factorizations, extra)
                self.assertEqual(factor.call_count, curve.audit.factorizations + extra)
                self.assertEqual(fit.retained, (0, 2))
                close(fit.optimized_loss, curve.losses[1])

    def test_audit_small_drop_and_reject_material_regression_without_clamping(self):
        W = tensor(((1, 0, 2**30),))
        H = torch.eye(3, device=DEVICE, dtype=torch.float64)
        args = W, H, singletons(3), (0, 1, 2)
        small = 1 - 2.0**-50

        # A large final loss must not set the error scale for the first two.
        def scan(middle):
            return patch.object(torch, "cumsum", return_value=tensor(((1, middle, 2**60),))[0])

        with scan(small):
            curve = backend.sweep_losses(*args, policy=POLICY)
        self.assertEqual(curve.losses[2], small)
        self.assertEqual(curve.audit.max_relative_drop, 1 - small)
        with scan(0.9), self.assertRaisesRegex(ValueError, "decrease"):
            backend.sweep_losses(*args, policy=POLICY)

    def test_host_reads_do_not_scale_with_ranks_or_tiles(self):
        def reads(d, outputs):
            W = torch.ones((outputs, d), device=DEVICE, dtype=torch.float64)
            H = torch.eye(d, device=DEVICE, dtype=torch.float64)
            calls, transfers = [], []
            with ExitStack() as stack:
                for name in ("item", "__bool__", "__float__", "tolist", "cpu"):
                    original = getattr(torch.Tensor, name)

                    def observe(self, *args, method=original, **kwargs):
                        calls.append(method.__name__)
                        if method.__name__ == "tolist":
                            transfers.append(tuple(self.shape))
                        return method(self, *args, **kwargs)

                    stack.enter_context(patch.object(torch.Tensor, name, observe))
                backend.sweep_losses(
                    W, H, singletons(d), tuple(range(d)), policy=POLICY._replace(rhs_width=1),
                )
            # One pivot and condition pair, then the curve and a scalar diagnostic.
            self.assertEqual(transfers, [(2,), (d + 2,)])
            return calls

        self.assertCountEqual(reads(3, 1), reads(17, 5))

    def test_reject_invalid_geometry_inputs_and_failed_factors(self):
        W, H = tensor(MULTI), tensor(H_C)
        for groups, order in (
            ((), ()), (((0, 1), (1, 3)), (0, 1)), (((0,), (1, 2, 3)), (0, 1)),
            (PAIRS, (1,)), (PAIRS, (0, 0)), (PAIRS, (0, 2)),
        ):
            with self.subTest(groups=groups, order=order), self.assertRaises(ValueError):
                backend.sweep_losses(W, H, groups, order, policy=POLICY)
        with self.assertRaises(TypeError):
            backend.sweep_losses(W, H, PAIRS, (False, 1), policy=POLICY)
        for w, h in (
            (W.float(), H), (W[0], H), (W, H[:2]), (W, H.tril()), (W, H * 0), (W, -H),
            (W * float("inf"), H), (W, H * float("nan")), (W * 1e200, H), (W * 1e-200, H),
        ):
            with self.assertRaises(ValueError):
                backend.sweep_losses(w, h, PAIRS, (0, 1), policy=POLICY)

    def test_memory_refusal_before_factorization(self):
        low = POLICY.memory._replace(host_cap_bytes=1, gpu_cap_bytes=1)
        with patch.object(torch.linalg, "cholesky_ex") as factor, self.assertRaises(MemoryError):
            backend.sweep_losses(
                tensor(MULTI), tensor(H_C), PAIRS, (0, 1), policy=POLICY._replace(memory=low),
            )
        factor.assert_not_called()
