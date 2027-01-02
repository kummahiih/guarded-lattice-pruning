"""Generated rank-deficient calibration on CPU or the requested CUDA device."""

from fractions import Fraction
from itertools import combinations
import os
import unittest
from unittest.mock import patch

import torch

from guarded_lattice_pruning import refit as exact_refit, torch_backend as backend
from guarded_lattice_pruning.gpu_memory import MemoryPolicy


DEVICE = torch.device(os.environ.get("GLP_TEST_DEVICE", "cpu"))
POLICY = backend.TorchPolicy(str(DEVICE), MemoryPolicy(free_gpu_bytes=1 << 30),
                             chunk_rows=1, rhs_width=1)
GROUPS = ((0,), (1,), (2,), (3,))
RAW = ((4, 0, 6, 0), (0, 2, 0, 0), (6, 0, 9, 0), (0, 0, 0, 0))


def tensor(values):
    return torch.tensor(values, dtype=torch.float64, device=DEVICE)


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)


class AjaxDampingTests(unittest.TestCase):
    def test_one_valid_row_and_strict_defaults(self):
        W = tensor([[1, 1]])
        rows = tensor([[1, 1], [float("nan"), 9]])
        valid = torch.tensor([True, False], device=DEVICE)
        moment = backend.calibration_moment([(rows, valid)], policy=POLICY, damping=1)
        self.assertEqual(moment.audit.valid_rows, 1)
        H = moment.raw
        fit = backend.refit(W, H, (1,), policy=POLICY, allow_psd=True, damping=moment.damping)
        self.assertEqual(fit.retained, (0,))
        close(fit.weights, tensor([[1.5]]))
        close(fit.raw_loss, 0.25)
        close(fit.optimized_loss, 1.5)
        self.assertEqual(fit.audit.psd.raw_scale, 1)
        self.assertEqual(fit.audit.psd.damping, 1)
        self.assertEqual(fit.audit.factorizations, 1)
        close(H, tensor([[1, 1], [1, 1]]))
        for eta in (0, 1):
            with self.assertRaises(ValueError):
                backend.refit(W, H, (1,), policy=POLICY, damping=eta)
            with self.assertRaises(ValueError):
                backend.plan(W, H, GROUPS[:2], (), policy=POLICY, damping=eta)

    def test_every_mask_against_exact_solve_and_original_rows(self):
        # Two rows, four channels, columns 0 and 2 identical. Tile both outputs.
        rows = ((1, 2, 1, 0), (-1, 0, -1, 3))
        weights = ((1, 0, 2, 1), (-1, 1, 2, 0))
        X, W, bias = tensor(rows), tensor(weights), tensor([3, -5])
        eta = Fraction(1, 4)
        H = backend.calibration_moment(X.split(1), policy=POLICY).raw
        original = H.clone()
        metric = tuple(
            tuple(Fraction(sum(x[i] * x[j] for x in rows), len(rows))
                  + (eta if i == j else 0) for j in range(4))
            for i in range(4)
        )
        for rank in range(5):
            for deleted in combinations(reversed(range(4)), rank):
                with self.subTest(deleted=deleted):
                    ids, coefficients, loss = exact_refit(weights, metric, deleted)
                    fit = backend.refit(W, H, deleted, policy=POLICY, bias=bias,
                                        allow_psd=True, damping=float(eta))
                    self.assertEqual(fit.retained, ids)
                    self.assertEqual(fit.weights.device, DEVICE)
                    self.assertEqual(fit.audit.device, DEVICE)
                    self.assertEqual(fit.audit.psd.raw_scale, 4.5)
                    close(fit.bias, bias)
                    close(fit.weights, tensor([list(map(float, r)) for r in coefficients]))
                    close(fit.optimized_loss, float(loss))
                    residual = W.clone()
                    if ids:
                        residual[:, list(ids)] -= fit.weights
                    raw = (X @ residual.T).square().sum().item() / len(X)
                    close(fit.raw_loss, raw)
                    close(fit.optimized_loss, raw + float(eta) * residual.square().sum().item())
        torch.testing.assert_close(H, original, rtol=0, atol=0)
        torch.testing.assert_close(W, tensor(weights), rtol=0, atol=0)

    def test_guards_scores_windows_and_exports_match_single_shift(self):
        W, H = tensor([[1, 1, 1, 1]]), tensor(RAW)
        metric = H + torch.eye(4, dtype=W.dtype, device=DEVICE)
        scores = backend.shared_static_order(W, metric, GROUPS, policy=POLICY)
        close(scores.scores, (1.4, 3.0, 2.8, 1.0))
        flag = (3, 1, 0, 2)
        for guard in ("segment", "two_pass"):
            for options in (dict(candidate=flag), dict(window_size=4), dict(window_size=2)):
                with self.subTest(guard=guard, options=options):
                    kwargs = dict(policy=POLICY, guard=guard, **options)
                    expected = backend.plan(W, metric, GROUPS, range(5), **kwargs)
                    result = backend.plan(W, H, GROUPS, range(5), allow_psd=True,
                                          damping=1, **kwargs)
                    self.assertIsNone(result.fallback_reason)
                    self.assertEqual(result.audit.device, DEVICE)
                    self.assertEqual(result.audit.dtype, torch.float64)
                    self.assertEqual(result.audit.damping, 1)
                    self.assertEqual(result.audit.psd.raw_scale, 9)
                    close(result.audit.static_scores, scores.scores)
                    self.assertEqual(result.static_order, scores.order)
                    self.assertEqual(result.candidate_order, expected.candidate_order)
                    self.assertEqual(result.order, expected.order)
                    self.assertEqual(result.audit.sources, expected.audit.sources)
                    close(result.static_losses, expected.static_losses)
                    close(result.candidate_losses, expected.candidate_losses)
                    close(result.losses, expected.losses)
                    if result.audit.windows:
                        self.assertFalse(result.audit.windows.fallbacks)
                    if options.get("window_size") == 2:
                        # Conditioning on (3, 0) reduces variance 10 to 14/5.
                        self.assertEqual(result.candidate_order, (3, 0, 2, 1))
                    else:
                        self.assertEqual(result.candidate_order, flag)
                        close(result.losses[3], 28.0 if guard == "segment" else 5.4)
                    for r, fit in result.fits.items():
                        self.assertEqual(fit.retained, expected.fits[r].retained)
                        self.assertEqual(fit.audit.psd, result.audit.psd)
                        close(fit.weights, expected.fits[r].weights)
                        close(fit.optimized_loss, expected.fits[r].raw_loss)
        torch.testing.assert_close(H, tensor(RAW), rtol=0, atol=0)

    def test_unresolved_tie_rechecks_both_masks_without_rescreening(self):
        W, H = tensor([[1, 1]]), tensor([[1, 1], [1, 1]])
        with patch.object(torch.linalg, "eigvalsh", wraps=torch.linalg.eigvalsh) as screen:
            result = backend.plan(W, H, GROUPS[:2], (1,), policy=POLICY, candidate=(1, 0),
                                  allow_psd=True, damping=1)
        screen.assert_called_once()
        self.assertEqual(result.audit.rechecked_ranks, (1,))
        self.assertEqual(result.audit.vetoed_ranks, (1,))
        self.assertEqual(result.audit.validation_refits, 2)
        close(result.static_losses[1], 1.5)
        close(result.candidate_losses[1], 1.5)
        close(result.fits[1].raw_loss, 0.25)

    def test_storage_regression_restores_static_path(self):
        # With the last teacher weight at 2**25, FP32 loses a 5/4 correction.
        W = tensor([[1, 1, 1, 2**25]])
        H = tensor([[4, 0, 6, 0], [0, 27, 0, 20], [6, 0, 9, 0], [0, 20, 0, 15]])
        options = dict(policy=POLICY, candidate=(0, 1, 2, 3), damping=1, allow_psd=True)
        full = backend.plan(W, H, GROUPS, (2,), **options)
        self.assertEqual(full.order, options["candidate"])
        close(full.fits[2].optimized_loss, 22 / 5)
        cast = backend.plan(W, H, GROUPS, (2,), export_dtype=torch.float32, **options)
        self.assertEqual(cast.audit.export_veto_rank, 2)
        self.assertIn("rank 2", cast.fallback_reason)
        self.assertEqual(cast.order, (0, 2, 1, 3))
        self.assertEqual(cast.losses, cast.static_losses)
        close(cast.audit.stored_comparisons[2], (27.0, 147 / 5))
        fit = cast.fits[2]
        self.assertEqual(fit.retained, (1, 3))
        self.assertEqual(fit.weights.dtype, torch.float32)
        close(fit.raw_loss, 25.0)
        close(fit.optimized_loss, 27.0)

    def test_zero_moment_and_rank_zero_cast(self):
        W, H = tensor([[1 + 2.0**-26]]), tensor([[0]])
        result = backend.plan(W, H, GROUPS[:1], (0, 1), policy=POLICY, damping=2,
                              allow_psd=True, export_dtype=torch.float32)
        self.assertEqual(result.audit.psd.raw_scale, 0)
        self.assertEqual(result.fits[0].raw_loss, 0)
        self.assertEqual(result.fits[0].optimized_loss, 2.0**-51)
        self.assertEqual(result.fits[1].raw_loss, 0)
        close(result.fits[1].optimized_loss, 2 * W.item()**2)

    def assert_rejected(self, W, H, eta, message, *, policy=POLICY, error=ValueError,
                        allow_psd=True):
        options = dict(policy=policy, damping=eta, allow_psd=allow_psd)
        with self.assertRaisesRegex(error, message):
            backend.refit(W, H, (1,), **options)
        with self.assertRaisesRegex(error, message):
            backend.plan(W, H, GROUPS[:2], (), **options)

    def test_indefinite_input_cannot_be_rescued_by_a_large_shift(self):
        W, H = tensor([[1, 1]]), tensor([[1, 2], [2, 1]])
        # Eigenvalues -1 and 3 become 1 and 5. The retained block is SPD too.
        backend.refit(W, H + 2 * torch.eye(2, dtype=W.dtype, device=DEVICE), (1,), policy=POLICY)
        self.assert_rejected(W, H, 2, "raw PSD check failed")
        self.assert_rejected(W, H * 2.0**-70, 2, "raw PSD check failed")
        self.assert_rejected(W, tensor([[-1, 0], [0, 1]]), 2, "negative raw variance")
        self.assert_rejected(W, tensor([[1, 1], [0, 1]]), 2, "symmetric")

    def test_invalid_or_unreliable_shift_and_fp32_work_policy(self):
        W, H = tensor([[1, 1]]), tensor([[1, 1], [1, 1]])
        for eta in (0, -1, 10**400, float("nan"), float("inf")):
            with self.subTest(eta=eta):
                self.assert_rejected(W, H, eta, "damping")
        self.assert_rejected(W, H, True, "damping", error=TypeError)
        self.assert_rejected(W, H, 1, "allow_psd", allow_psd=1, error=TypeError)
        self.assert_rejected(W, H, 2.0**-60, "unreliable")
        self.assert_rejected(W, H, 2.0**-30, "ill-conditioned")
        self.assert_rejected(W, H, 1, "FP64", policy=POLICY._replace(dtype=torch.float32))
        scale = 2.0**-70
        fit = backend.refit(W, H * scale, (1,), policy=POLICY, allow_psd=True, damping=scale)
        close(fit.weights, tensor([[1.5]]))
        close(fit.optimized_loss / scale, 1.5)

    def test_nonfinite_inputs_and_spectral_failure(self):
        W, H = tensor([[1, 1]]), tensor([[1, 1], [1, 1]])
        for bad in (float("nan"), float("inf"), -float("inf")):
            self.assert_rejected(W, tensor([[1, 1], [1, bad]]), 1, "nonfinite")
            self.assert_rejected(tensor([[bad, 1]]), H, 1, "nonfinite")
        with patch.object(torch.linalg, "eigvalsh", return_value=tensor([0, float("inf")])):
            self.assert_rejected(W, H, 1, "raw PSD check failed")
        with patch.object(torch.linalg, "eigvalsh", side_effect=RuntimeError("solver failed")):
            with self.assertRaisesRegex(RuntimeError, "solver failed") as caught:
                backend.plan(W, H, GROUPS[:2], (), policy=POLICY, allow_psd=True, damping=1)
            self.assertIn("raw scale=1.0, damping=1.0", caught.exception.__notes__[0])

    def test_shift_workspace_and_preflight_before_spectral_check(self):
        W, H = tensor([[1, 1, 1, 1]]), tensor(RAW)
        metric = H + torch.eye(4, dtype=W.dtype, device=DEVICE)
        options = dict(policy=POLICY, window_size=2)
        direct = backend.plan(W, metric, GROUPS, (2,), **options)
        shifted = backend.plan(W, H, GROUPS, (2,), allow_psd=True, damping=1, **options)
        gpu = DEVICE.type == "cuda"

        def peak(plan):
            return plan.total_gpu_bytes if gpu else plan.host_bytes

        square = H.numel() * H.element_size()
        for a, b in ((direct.audit.scores, shifted.audit.scores),
                     (direct.audit.windows, shifted.audit.windows),
                     (direct.audit.curves[0], shifted.audit.curves[0])):
            self.assertEqual(peak(b.plan) - peak(a.plan), square)
        # Refit releases the shifted copy and reuses the gathered matrix.
        self.assertEqual(peak(direct.fits[2].audit.plan), peak(shifted.fits[2].audit.plan))
        cap = "gpu_cap_bytes" if gpu else "host_cap_bytes"
        limit = peak(shifted.audit.scores.plan) - 1
        low = POLICY._replace(memory=POLICY.memory._replace(**{cap: limit}))
        with patch.object(torch.linalg, "eigvalsh") as screen:
            with self.assertRaises(MemoryError):
                backend.plan(W, H, GROUPS, (2,), policy=low, allow_psd=True, damping=1)
            screen.assert_not_called()
