"""Run on CPU or set GLP_TEST_DEVICE to an approved CUDA device."""

import os
import unittest
from fractions import Fraction
from unittest.mock import patch

import torch

from guarded_lattice_pruning import plan as exact_plan, torch_backend as backend
from guarded_lattice_pruning.gpu_memory import MemoryPolicy


DEVICE = torch.device(os.environ.get("GLP_TEST_DEVICE", "cpu"))
POLICY = backend.TorchPolicy(str(DEVICE), MemoryPolicy(free_gpu_bytes=1 << 30))
W_A = ((1, 1, 1),)
H_A = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
FLAG_A = (1, 0, 2)
H_C = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))
H_E = (
    (6, 5, 2, 0, 0), (5, 16, 12, 0, 0), (2, 12, 16, 0, 0),
    (0, 0, 0, 24, 24), (0, 0, 0, 24, 32),
)


def tensor(rows):
    return torch.tensor([list(map(float, row)) for row in rows], dtype=torch.float64, device=DEVICE)


def singletons(d):
    return tuple((i,) for i in range(d))


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)


class TorchPlanTests(unittest.TestCase):
    def check_plan(self, weights, raw, candidate, budgets, guard="two_pass", *,
                   groups=None, eta=Fraction(0), bias=None):
        if groups is None:
            groups = singletons(len(raw))
        metric = tuple(
            tuple(x + eta if i == j else x for j, x in enumerate(row))
            for i, row in enumerate(raw)
        )
        exact = exact_plan(weights, metric, groups, budgets, candidate=candidate, guard=guard)
        W, H = tensor(weights), tensor(raw)
        result = backend.plan(
            W, H, groups, iter(budgets), candidate=candidate, guard=guard,
            damping=float(eta), bias=bias, policy=POLICY,
        )
        self.assertEqual(result.audit.device, DEVICE)
        self.assertEqual(result.static_order, exact.static_order)
        self.assertEqual(result.candidate_order, exact.candidate_order)
        self.assertEqual(result.order, exact.order)
        close(result.static_losses, tuple(map(float, exact.static_losses)))
        close(result.losses, tuple(map(float, exact.losses)))
        if candidate is None:
            self.assertIsNone(result.candidate_losses)
            self.assertIsNone(result.fallback_reason)
        else:
            close(result.candidate_losses, tuple(map(float, exact.candidate_losses)))
        self.assertEqual(set(result.fits), set(budgets))
        for rank, (retained, rows, loss) in exact.fits.items():
            with self.subTest(rank=rank):
                fit = result.fits[rank]
                self.assertEqual(fit.retained, retained)
                self.assertEqual(fit.weights.device, DEVICE)
                self.assertFalse(fit.weights.requires_grad)
                close(fit.weights, tensor(rows))
                close(fit.optimized_loss, float(loss))
                close(fit.optimized_loss, result.losses[rank])
                residual = W.clone()
                if retained:
                    residual[:, list(retained)] -= fit.weights
                close(fit.raw_loss, ((residual @ H) * residual).sum().item())
                if bias is not None:
                    close(fit.bias, bias)
        torch.testing.assert_close(W, tensor(weights), rtol=0, atol=0)
        torch.testing.assert_close(H, tensor(raw), rtol=0, atol=0)
        return result

    def test_a_sparse_repeated_and_empty_exports_guard_every_rank(self):
        for guard in ("segment", "two_pass"):
            for budgets in ((2, 0, 3, 2, 1, 0), (2,), ()):
                with self.subTest(guard=guard, budgets=budgets):
                    self.check_plan(W_A, H_A, FLAG_A, budgets, guard)

    def test_b_static_only(self):
        result = self.check_plan(((1, 1),), ((2, 1), (1, 2)), None, (2, 1, 0))
        close(result.losses, (0.0, 1.5, 6.0))

    def test_c_opposite_decisions_for_both_guards(self):
        for guard in ("segment", "two_pass"):
            for sign in (-1, 1):
                with self.subTest(guard=guard, sign=sign):
                    W = ((1, 1, sign, 1),)
                    self.check_plan(W, H_C, (0, 2, 1, 3), range(5), guard)

    def test_d_scaled_moment_and_fixed_bias(self):
        H = tuple(tuple(Fraction(x, 7) for x in row) for row in H_A)
        bias = tensor(((5,),))[0]
        result = self.check_plan(W_A, H, FLAG_A, (2,), bias=bias)
        close(result.fits[2].weights, tensor(((14 / 9,),)))
        close(result.fits[2].raw_loss, 38 / 63)
        close(bias, tensor(((5,),))[0])

    def test_e_greedy_and_flag_orders(self):
        for candidate in ((0, 3, 2, 1, 4), (0, 1, 2, 3, 4)):
            for guard in ("segment", "two_pass"):
                with self.subTest(candidate=candidate, guard=guard):
                    self.check_plan(((1, 1, -1, 1, 1),), H_E, candidate, (3, 2), guard)

    def test_f_sparse_export_above_eight_groups(self):
        H = tuple(row + (0,) * 6 for row in H_A) + tuple(
            tuple(30 if i == j else 0 for j in range(9)) for i in range(3, 9)
        )
        candidate = FLAG_A + tuple(range(3, 9))
        for guard, expected in (("two_pass", 38 / 9), ("segment", 23.0)):
            with self.subTest(guard=guard):
                result = self.check_plan(((1,) * 9,), H, candidate, (2,), guard)
                close(result.fits[2].optimized_loss, expected)

    def test_damped_switch_restores_original_ids_for_noncontiguous_pairs(self):
        # A permuted onto (4, 0, 5) with an independent second output.
        W = ((1, 0, 0, 0, 1, 1), (0, 1, -1, 1, 0, 0))
        H = (
            (3, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0),
            (0, 0, 0, 1, 0, 0), (0, 0, 0, 0, 4, 5), (0, 0, 0, 0, 5, 9),
        )
        groups = ((4, 1), (0, 3), (5, 2))
        result = self.check_plan(W, H, FLAG_A, (2, 1), groups=groups, eta=Fraction(1, 16))
        self.assertEqual(result.static_order, (0, 2, 1))
        self.assertEqual(result.order, (0, 1, 2))
        self.assertEqual(result.fits[2].retained, (2, 5))

    def test_reject_invalid_requests_without_device_fallback(self):
        args = tensor(W_A), tensor(H_A), singletons(3)
        for error, options in (
            (ValueError, dict(candidate=(0, 2, 0))), (TypeError, dict(candidate=(False, 1, 2))),
            (ValueError, dict(guard="other")), (ValueError, dict(budgets=(4,))),
            (TypeError, dict(budgets=(True,))), (ValueError, dict(damping=-1)),
            (ValueError, dict(export_dtype=torch.float16)), (TypeError, dict(profile=1)),
            (ValueError, dict(numerical=backend.NumericalPolicy(-1))),
        ):
            with self.subTest(options=options), self.assertRaises(error):
                backend.plan(*args, policy=POLICY, **({"budgets": ()} | options))
        unavailable = POLICY._replace(device=f"cuda:{torch.cuda.device_count()}")
        with self.assertRaises(RuntimeError):
            backend.plan(*args, (), policy=unavailable)

    def test_sweep_and_refit_counts_with_duplicate_requests(self):
        args = tensor(W_A), tensor(H_A), singletons(3)
        for candidate, budgets, scans, exports in (
            ((0, 2, 1), (), 1, 0), (FLAG_A, (), 2, 0), (FLAG_A, (2, 1, 2, 1), 2, 2),
        ):
            with (
                self.subTest(candidate=candidate, budgets=budgets),
                patch.object(backend, "_sweep_order", wraps=backend._sweep_order) as sweep,
                patch.object(backend, "refit", wraps=backend.refit) as fit,
            ):
                result = backend.plan(*args, budgets, policy=POLICY, candidate=candidate)
                self.assertEqual(sweep.call_count, scans)
                self.assertEqual(len(result.audit.curves), scans)
                self.assertEqual(fit.call_count, exports)
                self.assertEqual(result.audit.output_refits, exports)
                self.assertEqual(result.audit.validation_refits, 0)
                if scans == 1:
                    self.assertIs(result.candidate_losses, result.static_losses)
                else:
                    self.assertEqual(result.audit.sources, ("static", "static", "candidate", "static"))
                    self.assertEqual(result.order, (0, 1, 2))
                    self.assertEqual(result.candidate_losses[-1], result.static_losses[-1])

    def test_distinct_ties_get_direct_checks_and_vetoes_even_without_exports(self):
        H = torch.eye(3, dtype=torch.float64, device=DEVICE)
        for guard in ("segment", "two_pass"):
            with self.subTest(guard=guard), patch.object(backend, "refit", wraps=backend.refit) as fit:
                result = backend.plan(
                    tensor(W_A), H, singletons(3), (), policy=POLICY, guard=guard, candidate=FLAG_A,
                )
                self.assertEqual(result.order, (0, 1, 2))
                self.assertEqual(result.audit.rechecked_ranks, (1,))
                self.assertEqual(result.audit.vetoed_ranks, (1,))
                self.assertEqual(result.audit.validation_refits, 2)
                self.assertEqual(fit.call_count, 2)
                self.assertFalse(result.fits)

    def test_failed_challenger_falls_back_and_failed_baseline_raises(self):
        args = tensor(W_A), tensor(H_A), singletons(3), (2,)
        sweep = backend.sweep_losses

        def fail_alternative(W, H, groups, order, **kwargs):
            if order == FLAG_A:
                raise ValueError("unreliable candidate")
            return sweep(W, H, groups, order, **kwargs)

        with patch.object(backend, "sweep_losses", fail_alternative):
            result = backend.plan(*args, candidate=FLAG_A, policy=POLICY)
        self.assertIn("unreliable candidate", result.fallback_reason)
        self.assertIsNone(result.candidate_losses)
        self.assertEqual(result.order, result.static_order)
        close(result.fits[2].optimized_loss, 23.0)
        with patch.object(backend, "sweep_losses", side_effect=ValueError("baseline")):
            with self.assertRaisesRegex(ValueError, "baseline"):
                backend.plan(*args, candidate=FLAG_A, policy=POLICY)
        for eta in (0.0, 1.0):
            with self.assertRaises(ValueError):
                backend.plan(args[0], args[1] * 0, args[2], (), policy=POLICY, damping=eta)

    def test_partial_recheck_failure_preserves_audit_and_never_hides_baseline_error(self):
        H = torch.eye(3, dtype=torch.float64, device=DEVICE)
        args = tensor(W_A), H, singletons(3), ()
        refit = backend.refit

        def fail_second_candidate(W, H, deleted, **kwargs):
            if deleted == (1, 2):
                raise ValueError("unreliable recheck")
            return refit(W, H, deleted, **kwargs)

        with patch.object(backend, "refit", fail_second_candidate):
            result = backend.plan(*args, policy=POLICY, candidate=(1, 2, 0))
        self.assertIn("unreliable recheck", result.fallback_reason)
        self.assertEqual(result.order, (0, 1, 2))
        self.assertEqual(result.audit.rechecked_ranks, (1, 2))
        self.assertEqual(result.audit.vetoed_ranks, (1, 2))
        self.assertEqual(result.audit.validation_refits, 4)
        with patch.object(backend, "refit", side_effect=ValueError("baseline")):
            with self.assertRaisesRegex(ValueError, "baseline"):
                backend.plan(*args, policy=POLICY, candidate=(1, 2, 0))

    def test_rounding_reverses_gain_and_restores_the_static_path(self):
        # At 2**25, rounding the fitted last column to FP32 loses a 5/4 correction.
        W = tensor(((1, 1, 1, 2**25),))
        H = tensor(((4, 0, 5, 0), (0, 28, 0, 20), (5, 0, 9, 0), (0, 20, 0, 16)))
        args = W, H, singletons(4), (2, 1, 2)
        candidate = (0, 1, 2, 3)
        full = backend.plan(*args, policy=POLICY, candidate=candidate)
        self.assertEqual(full.order, candidate)
        close(full.fits[2].optimized_loss, 38 / 9)

        cast = backend.plan(*args, policy=POLICY, candidate=candidate, export_dtype=torch.float32)
        self.assertIn("rank 2", cast.fallback_reason)
        self.assertEqual(cast.audit.export_veto_rank, 2)
        self.assertEqual(cast.order, (0, 2, 1, 3))
        self.assertEqual(cast.losses, cast.static_losses)
        self.assertEqual(cast.audit.sources, ("static",) * 5)
        self.assertEqual(cast.fits[2].retained, (1, 3))
        self.assertEqual(cast.fits[2].weights.dtype, torch.float32)
        close(cast.fits[2].optimized_loss, 23.0)
        stored_static, stored_candidate = cast.audit.stored_comparisons[2]
        close(stored_static, 23.0)
        close(stored_candidate, 38 / 9 + 25)

    def test_rank_zero_cast_measures_stored_weights_and_rejects_overflow(self):
        H = tensor(((1,),))
        value = 1 + 2.0**-26
        result = backend.plan(
            tensor(((value,),)), H, ((0,),), (0,), policy=POLICY, export_dtype=torch.float32,
        )
        self.assertEqual(result.losses[0], 0)
        self.assertEqual(result.fits[0].raw_loss, 2.0**-52)
        with self.assertRaisesRegex(ValueError, "stored coefficients"):
            backend.plan(
                tensor(((1e40,),)), H, ((0,),), (0,), policy=POLICY, export_dtype=torch.float32,
            )

    def test_profiling_is_opt_in_and_reserves_prior_exports(self):
        args = tensor(W_A), tensor(H_A), singletons(3), (0, 2)
        with patch.object(torch.cuda, "synchronize", wraps=torch.cuda.synchronize) as sync:
            normal = backend.plan(*args, policy=POLICY, candidate=FLAG_A)
            self.assertFalse(normal.audit.stage_seconds)
            sync.assert_not_called()
            timed = backend.plan(*args, policy=POLICY, candidate=FLAG_A, profile=True)
            self.assertEqual(bool(sync.call_count), DEVICE.type == "cuda")
        self.assertEqual(timed.order, normal.order)
        stages = timed.audit.stage_seconds
        for key in ("scores", "static_curve", "candidate_curve", "guard", "exports",
                    "transfers", "audit"):
            self.assertGreaterEqual(stages[key], 0.0)
        p0, p2 = (normal.fits[rank].audit.plan.policy for rank in (0, 2))
        field = "other_model_bytes" if DEVICE.type == "cuda" else "host_workspace_bytes"
        self.assertEqual(getattr(p2, field) - getattr(p0, field), 3 * 8)
        low = POLICY.memory._replace(host_cap_bytes=1, gpu_cap_bytes=1)
        with patch.object(torch.linalg, "cholesky_ex") as factor, self.assertRaises(MemoryError):
            backend.plan(*args, policy=POLICY._replace(memory=low), damping=0.25)
        factor.assert_not_called()
