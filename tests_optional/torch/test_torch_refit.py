"""Run on CPU or set GLP_TEST_DEVICE to an approved CUDA device."""

import os
import unittest
from fractions import Fraction
from itertools import combinations
from unittest.mock import patch

import torch

from guarded_lattice_pruning import refit as exact_refit
from guarded_lattice_pruning.gpu_memory import MemoryPolicy
from guarded_lattice_pruning.torch_backend import TorchPolicy, calibration_moment, refit


DEVICE = torch.device(os.environ.get("GLP_TEST_DEVICE", "cpu"))
POLICY = TorchPolicy(str(DEVICE), MemoryPolicy(free_gpu_bytes=1 << 30))
H_B = ((2, 1), (1, 2))
H_C = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))
H_E = (
    (6, 5, 2, 0, 0), (5, 16, 12, 0, 0), (2, 12, 16, 0, 0),
    (0, 0, 0, 24, 24), (0, 0, 0, 24, 32),
)
MULTI = ((1, 1, 0), (0, -2, 1), (0, 0, 0))
COUPLED = ((2, 1, 1), (1, 3, 0), (1, 0, 2))


def tensor(values, **kwargs):
    return torch.tensor(values, dtype=torch.float64, device=DEVICE, **kwargs)


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)


class TorchRefitTests(unittest.TestCase):
    def check_masks(self, weights, moment, eta=Fraction(0)):
        W, H = tensor(weights), tensor(moment)
        d = len(moment)
        damped = tuple(
            tuple(x + eta if i == j else x for j, x in enumerate(row))
            for i, row in enumerate(moment)
        )
        for rank in range(d + 1):
            for deleted in combinations(reversed(range(d)), rank):
                with self.subTest(deleted=deleted):
                    ids, fit, loss = exact_refit(weights, damped, deleted)
                    result = refit(W, H, iter(deleted), policy=POLICY, damping=float(eta))
                    self.assertEqual(result.retained, ids)
                    self.assertEqual(result.damping, float(eta))
                    self.assertIsNone(result.bias)
                    close(result.weights, tensor([list(map(float, row)) for row in fit]))
                    close(result.optimized_loss, float(loss))

                    padded = torch.zeros_like(W)
                    if ids:
                        padded[:, list(ids)] = result.weights
                    residual = W - padded
                    raw = (residual @ H @ residual.T).trace().item()
                    close(result.raw_loss, raw)
                    penalty = float(eta) * residual.square().sum().item()
                    close(result.optimized_loss, raw + penalty)

                    audit = result.audit
                    self.assertEqual(audit.device, DEVICE)
                    self.assertEqual(audit.dtype, torch.float64)
                    self.assertEqual(audit.symmetry_error, 0)
                    self.assertGreater(audit.relative_pivot, 0)
                    self.assertGreater(audit.rcond, 0)
                    self.assertLessEqual(audit.scaled_residual, audit.tolerance)

    def test_all_masks_against_exact_refits(self):
        for name, W, H in (
            ("A", ((1, 1, 1),), ((4, 0, 5), (0, 3, 0), (5, 0, 9))),
            ("B", ((1, 1),), H_B),
            ("C-", ((1, 1, -1, 1),), H_C),
            ("C+", ((1, 1, 1, 1),), H_C),
            ("E", ((1, 1, -1, 1, 1),), H_E),
            ("zero regressor", ((1, 0),), H_B),
            ("multiple outputs", MULTI, COUPLED),
        ):
            with self.subTest(fixture=name):
                self.check_masks(W, H)

    def test_damped_fit_and_padded_objectives(self):
        self.check_masks(MULTI, COUPLED, eta=Fraction(1, 4))

    def test_refit_from_streamed_moment_applies_damping_once(self):
        batches = [tensor([[1, 1], [1, 0]]), tensor([[0, 1]])]
        moment = calibration_moment(batches, policy=POLICY, damping=1 / 3)
        result = refit(tensor([[1, 1]]), moment.raw, (0,), policy=POLICY,
                       damping=moment.damping)
        close(result.weights, tensor([[4 / 3]]))
        close(result.raw_loss, 14 / 27)
        close(result.optimized_loss, 8 / 9)
        close(moment.raw, tensor(H_B) / 3)

    def test_tiling_and_fixed_bias_preserve_inputs(self):
        W, H = tensor(MULTI, requires_grad=True), tensor(COUPLED, requires_grad=True)
        bias = tensor([5, -2, 3])
        for width in (1, 2, 3):
            with self.subTest(width=width), torch.autocast(DEVICE.type):
                result = refit(W, H, [1], bias=bias, policy=POLICY._replace(rhs_width=width))
                self.assertEqual(result.audit.plan.rhs_width, width)
                self.assertFalse(result.weights.requires_grad)
                self.assertIsNone(result.weights.grad_fn)
                self.assertEqual(result.retained, (0, 2))
                close(result.weights, tensor([[5 / 3, -1 / 3], [-4 / 3, 5 / 3], [0, 0]]))
                close(result.optimized_loss, 35 / 3)
                close(result.bias, tensor([5, -2, 3]))
                self.assertTrue(torch.is_autocast_enabled(DEVICE.type))
        # A non-contiguous raw moment still needs its original diagonal
        # when evaluating the residual after a damped solve.
        strided = torch.stack((H, H), dim=-1)[..., 0]
        self.assertFalse(strided.is_contiguous())
        damped = refit(W, strided, [1], bias=bias, policy=POLICY, damping=0.25)
        residual = W.detach().clone()
        residual[:, [0, 2]] -= damped.weights
        close(damped.raw_loss, (residual @ H @ residual.T).trace().item())
        close(strided, H)
        for actual, expected in ((W, MULTI), (H, COUPLED), (bias, [5, -2, 3])):
            torch.testing.assert_close(actual, tensor(expected), rtol=0, atol=0)

    def test_tiny_scale_preserves_well_conditioned_fit(self):
        scale = 2.0**-70
        result = refit(tensor([[1, 1]]), tensor(H_B) * scale, (0,), policy=POLICY)
        close(result.weights, tensor([[1.5]]))
        close(result.raw_loss / scale, 1.5)

    def test_unreliable_positive_pivots_even_with_zero_rhs(self):
        for H in (((1, 0), (0, 2.0**-60)), ((1, 1), (1, 1 + 2.0**-50))):
            with self.subTest(H=H), self.assertRaises(ValueError):
                refit(tensor([[0, 0]]), tensor(H), (1,), policy=POLICY)

    def test_condition_check_can_veto_an_acceptable_pivot(self):
        # This diagonal passes the relative pivot threshold, but its
        # reciprocal condition number is below sqrt(machine epsilon).
        H = tensor([[1, 0], [0, 2.0**-31]])
        with self.assertRaisesRegex(ValueError, "ill-conditioned"):
            refit(tensor([[0, 0]]), H, (1,), policy=POLICY)

    def test_validate_full_raw_moment_for_every_mask_size(self):
        for H in (((2, 1), (0, 2)), ((1, 1), (1, 1)), ((1, 2), (2, 1))):
            for deleted in ((), (1,), (0, 1)):
                for damping in (0.0, 2.0):
                    with self.subTest(H=H, deleted=deleted, damping=damping):
                        with self.assertRaises(ValueError):
                            refit(tensor([[1, 1]]), tensor(H), deleted, policy=POLICY,
                                  damping=damping)

    def test_nonfinite_inputs_and_overflow(self):
        W, H = tensor([[1, 1]]), tensor(H_B)
        for bad in (float("nan"), float("inf"), -float("inf")):
            for w, h, bias in (
                (tensor([[1, bad]]), H, None), (W, tensor([[2, 1], [1, bad]]), None),
                (W, H, tensor([bad])),
            ):
                with self.assertRaises(ValueError):
                    refit(w, h, (1,), policy=POLICY, bias=bias)
        with self.assertRaises(ValueError):
            refit(tensor([[1e308, 1]]), H, (0, 1), policy=POLICY)

    def test_invalid_damping_and_coordinate_ids(self):
        W, H = tensor([[1, 1]]), tensor(H_B)
        for eta in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                refit(W, H, (0,), policy=POLICY, damping=eta)
        with self.assertRaises(TypeError):
            refit(W, H, (0,), policy=POLICY, damping=True)
        for deleted, error in (((1, 1), ValueError), ((2,), ValueError), ((True,), TypeError)):
            with self.assertRaises(error):
                refit(W, H, deleted, policy=POLICY)

    def test_invalid_shapes_precision_and_device(self):
        W, H = tensor([[1, 1]]), tensor(H_B)
        other = torch.empty((2, 2), dtype=torch.float64, device="meta")
        for w, h, bias in (
            (W[0], H, None), (W[:0], H, None), (W[:, :1], H, None), (W, H[:1], None),
            (W, H, tensor([1, 2])), (W.float(), H, None), (W, other, None),
        ):
            with self.assertRaises(ValueError):
                refit(w, h, (), policy=POLICY, bias=bias)

    def test_failed_factor_status_prevents_solve(self):
        cholesky = torch.linalg.cholesky_ex

        def failed(*args, **kwargs):
            factor, info = cholesky(*args, **kwargs)
            return factor, info.fill_(1)

        with (
            patch.object(torch.linalg, "cholesky_ex", side_effect=failed) as factor,
            patch.object(torch.linalg, "solve_triangular") as solve,
            self.assertRaises(ValueError),
        ):
            refit(tensor([[1, 1]]), tensor(H_B), (1,), policy=POLICY)
        factor.assert_called()
        solve.assert_not_called()

    def test_finite_but_incorrect_solve_is_rejected(self):
        solve = torch.linalg.solve_triangular

        def inaccurate(*args, **kwargs):
            return solve(*args, **kwargs).mul_(1.01)

        with (
            patch.object(torch.linalg, "solve_triangular", side_effect=inaccurate),
            self.assertRaises(ValueError),
        ):
            refit(tensor([[1, 1]]), tensor(H_B), (1,), policy=POLICY)

    def test_memory_refusal_before_factorization(self):
        low = POLICY.memory._replace(host_cap_bytes=1, gpu_cap_bytes=1)
        with patch.object(torch.linalg, "cholesky_ex") as factor, self.assertRaises(MemoryError):
            refit(tensor([[1, 1]]), tensor(H_B), (1,), policy=POLICY._replace(memory=low))
        factor.assert_not_called()
