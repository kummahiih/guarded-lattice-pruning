"""Run on CPU or set GLP_TEST_DEVICE to the designated CUDA device."""

import os
import unittest
import weakref
from fractions import Fraction
from unittest.mock import patch

import torch

from guarded_lattice_pruning import plan as exact_plan, torch_backend as backend
from guarded_lattice_pruning.gpu_memory import MemoryPolicy


DEVICE = torch.device(os.environ.get("GLP_TEST_DEVICE", "cpu"))
POLICY = backend.TorchPolicy(str(DEVICE), MemoryPolicy(free_gpu_bytes=1 << 30))
FAST = POLICY._replace(dtype=torch.float32)
W_A = ((1, 1, 1),)
H_A = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
FLAG_A = (1, 0, 2)
H_C = ((1, 0, 1, 0), (0, 3, 0, 3), (1, 0, 3, 0), (0, 3, 0, 7))


def tensor(rows):
    return torch.tensor([list(map(float, row)) for row in rows], dtype=torch.float64, device=DEVICE)


def singletons(d):
    return tuple((i,) for i in range(d))


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)


class TorchPrecisionTests(unittest.TestCase):
    def test_a_scores_and_both_sweeps_use_fp32_but_refits_use_fp64(self):
        W, H = tensor(W_A), tensor(H_A)
        with (
            patch.object(backend, "_score_tile", wraps=backend._score_tile) as score,
            patch.object(backend, "_sweep_order", wraps=backend._sweep_order) as sweep,
        ):
            result = backend.plan(W, H, singletons(3), (2,), policy=FAST, candidate=FLAG_A)
        self.assertTrue(score.called)
        self.assertEqual(sweep.call_count, 2)
        for call in score.call_args_list + sweep.call_args_list:
            for value in call.args[:2]:
                self.assertEqual((value.device, value.dtype), (DEVICE, torch.float32))
        for audit in (result.audit.scores, *result.audit.curves):
            self.assertEqual((audit.device, audit.dtype), (DEVICE, torch.float32))
            self.assertEqual(audit.plan.precision, "fp32")
        fit = result.fits[2]
        self.assertEqual((fit.audit.device, fit.audit.dtype), (DEVICE, torch.float64))
        self.assertEqual(fit.weights.dtype, torch.float64)
        close(fit.weights, tensor(((14 / 9,),)))
        self.assertTrue(torch.equal(W, tensor(W_A)))
        self.assertTrue(torch.equal(H, tensor(H_A)))

    def test_both_guards_agree_with_fp64_and_exact_a_and_c(self):
        for weights, raw, candidate in (
            (W_A, H_A, FLAG_A), (((1, 1, -1, 1),), H_C, (0, 2, 1, 3)),
            (((1, 1, 1, 1),), H_C, (0, 2, 1, 3)),
        ):
            groups = singletons(len(raw))
            for guard in ("segment", "two_pass"):
                with self.subTest(weights=weights, guard=guard):
                    options = dict(guard=guard, candidate=candidate)
                    exact = exact_plan(weights, raw, groups, (2,), **options)
                    args = tensor(weights), tensor(raw), groups, (2,)
                    full = backend.plan(*args, policy=POLICY, **options)
                    fast = backend.plan(*args, policy=FAST, **options)
                    self.assertIsNone(fast.fallback_reason)
                    self.assertEqual(fast.static_order, exact.static_order)
                    self.assertEqual(fast.order, exact.order)
                    self.assertEqual(fast.audit.sources, full.audit.sources)
                    close(full.losses, tuple(map(float, exact.losses)))
                    torch.testing.assert_close(fast.losses, full.losses, rtol=1e-5, atol=1e-7)
                    close(fast.fits[2].weights, full.fits[2].weights)

    def test_noncontiguous_groups_keep_the_original_metric_and_bias(self):
        weights = ((1, 0, 0, 0, 1, 1), (0, 1, -1, 1, 0, 0))
        raw = (
            (3, 0, 0, 0, 0, 0), (0, 1, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0),
            (0, 0, 0, 1, 0, 0), (0, 0, 0, 0, 4, 5), (0, 0, 0, 0, 5, 9),
        )
        groups = ((4, 1), (0, 3), (5, 2))
        eta = Fraction(1, 16)
        metric = tuple(tuple(x + eta * (i == j) for j, x in enumerate(row))
                       for i, row in enumerate(raw))
        exact = exact_plan(weights, metric, groups, (2,), candidate=FLAG_A)
        W, H, bias = tensor(weights), tensor(raw), tensor(((5, -2),))[0]
        result = backend.plan(W, H, groups, (2,), policy=FAST, candidate=FLAG_A,
                              damping=float(eta), bias=bias)
        self.assertEqual(result.order, exact.order)
        fit = result.fits[2]
        self.assertEqual(fit.retained, exact.fits[2][0])
        close(fit.weights, tensor(exact.fits[2][1]))
        close(fit.optimized_loss, float(exact.losses[2]))
        close(fit.bias, tensor(((5, -2),))[0])
        self.assertTrue(torch.equal(H, tensor(raw)))

    def test_cast_compares_both_stored_paths_against_the_original_teacher(self):
        H = tensor(((4, 0, 5, 0), (0, 28, 0, 20), (5, 0, 9, 0), (0, 20, 0, 16)))
        candidate = (0, 1, 2, 3)
        for offset, baseline, veto in ((0, 23.0, True), (1.5, 59.0, False)):
            with self.subTest(offset=offset):
                W = tensor(((1, 1, 1, 2**25 + offset),))
                args = W, H, singletons(4), (2, 1)
                full = backend.plan(*args, policy=FAST, candidate=candidate)
                close(full.fits[2].optimized_loss, 38 / 9)
                cast = backend.plan(*args, policy=FAST, candidate=candidate, export_dtype=torch.float32)
                close(cast.audit.stored_comparisons[2], (baseline, 38 / 9 + 25))
                self.assertEqual(cast.audit.export_veto_rank, 2 if veto else None)
                self.assertEqual(cast.order, cast.static_order if veto else candidate)
                self.assertEqual(cast.fits[2].audit.dtype, torch.float64)
                self.assertEqual(cast.fits[2].weights.dtype, torch.float32)
                close(cast.fits[2].optimized_loss, baseline if veto else 38 / 9 + 25)
                if veto:
                    self.assertEqual(cast.audit.sources, ("static",) * 5)
                    self.assertIsNotNone(cast.fallback_reason)

    def test_close_group_scores_replay_the_original_damped_reference(self):
        W = tensor(((1, 1),))
        H = tensor(((1 + 2.0**-26, 0), (0, 1)))
        result = backend.plan(W, H, singletons(2), (1,), policy=FAST, damping=0.25)
        trial = result.audit.fp32
        self.assertEqual(trial.order, (0, 1))
        self.assertEqual(trial.scores.uncertain_groups, ((0, 1),))
        self.assertEqual(trial.curves, ())
        self.assertEqual(trial.replays, 1)
        self.assertEqual(result.audit.scores.rechecks, 1)
        self.assertEqual(result.static_order, (1, 0))
        self.assertEqual(result.audit.dtype, torch.float64)
        close(result.losses, (0.0, 1.25, 2.5 + 2.0**-26))
        close(result.fits[1].raw_loss, 1.0)
        close(result.fits[1].optimized_loss, 1.25)

    def test_near_gain_resolves_in_both_directions_or_vetoes_a_true_tie(self):
        # Both perturbations round to b = 4.5. The distinct pair of masks
        # at rank two costs 5 and b + 1/2, respectively.
        static, proposal = (2, 0, 1), (2, 1, 0)
        for delta in (-2.0**-26, 0.0, 2.0**-26):
            with self.subTest(delta=delta):
                H = tensor(((2, 0, 1), (0, 4.5 + delta, 0), (1, 0, 1)))
                result = backend.plan(
                    tensor(W_A), H, singletons(3), (), policy=FAST, candidate=proposal,
                )
                audit = result.audit
                self.assertEqual(audit.fp32.uncertain_ranks, (2,))
                self.assertEqual(audit.fp32.replays, 1)
                self.assertEqual([x.dtype for x in audit.fp32.curves], [torch.float32] * 2)
                self.assertEqual([x.dtype for x in audit.curves], [torch.float64] * 2)
                self.assertEqual(audit.vetoed_ranks, () if delta else (2,))
                self.assertEqual(audit.validation_refits, 0 if delta else 2)
                self.assertEqual(result.order, proposal if delta < 0 else static)
                close(result.candidate_losses[2], 5.0 + delta)
                close(result.static_losses[2], 5.0)

    def test_conflicting_common_mask_replays_then_rejects_a_persistent_conflict(self):
        sweep = backend._sweep_order
        for persistent in (False, True):
            def disagree(W, H, groups, order, plan):
                curve = sweep(W, H, groups, order, plan)
                if order == FLAG_A and (persistent or W.dtype == torch.float32):
                    return curve._replace(losses=curve.losses[:-1] + (30.0,))
                return curve

            with self.subTest(persistent=persistent), patch.object(backend, "_sweep_order", disagree):
                result = backend.plan(
                    tensor(W_A), tensor(H_A), singletons(3), (2,), policy=FAST, candidate=FLAG_A,
                )
            self.assertEqual(result.audit.fp32.conflicting_ranks, (3,))
            self.assertEqual(result.audit.fp32.replays, 1)
            if persistent:
                self.assertIn("common masks", result.fallback_reason)
                self.assertEqual(result.order, result.static_order)
                self.assertIsNone(result.candidate_losses)
                close(result.fits[2].optimized_loss, 23.0)
            else:
                self.assertIsNone(result.fallback_reason)
                self.assertEqual(result.candidate_losses[-1], result.static_losses[-1])
                close(result.fits[2].optimized_loss, 38 / 9)

    def test_tiny_pivot_promotes_but_bad_original_cannot_be_rescued_by_damping(self):
        W = tensor(((1, 1),))
        H = tensor(((1, 0), (0, 2.0**-20)))
        result = backend.plan(W, H, singletons(2), (), policy=FAST)
        self.assertIn("pivot", result.audit.fp32.replay_reason)
        self.assertEqual(result.order, (1, 0))
        close(result.losses[1], 2.0**-20)
        for bad in (0, 2.0**-40, -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                backend.plan(W, tensor(((1, 0), (0, bad))), singletons(2), (),
                             policy=FAST, damping=2)

    def test_score_overflow_and_underflow_escalate_without_changing_device(self):
        for value in (2.0**70, 2.0**-160):
            with self.subTest(value=value):
                W, H = tensor(((value, 1),)), tensor(((1, 0), (0, 1)))
                result = backend.plan(W, H, singletons(2), (), policy=FAST)
                self.assertEqual(result.audit.fp32.replays, 1)
                self.assertEqual(result.audit.scores.device, DEVICE)
                self.assertEqual(result.audit.dtype, torch.float64)
                self.assertEqual(result.order, (0, 1) if value < 1 else (1, 0))
                self.assertEqual(result.losses[1], min(value**2, 1))

    def test_no_upcast_when_original_reference_is_unavailable(self):
        W, H = tensor(W_A), tensor(H_A)
        with patch.object(backend, "_checked_factor") as factor:
            for w, h in ((W, H.float()), (W.float(), H), (W.float(), H.float())):
                with self.assertRaisesRegex(ValueError, "FP64"):
                    backend.plan(w, h, singletons(3), (), policy=FAST)
            factor.assert_not_called()
        for bad in (H * float("inf"), H + tensor(((0, 0, 2.0**-30), (0, 0, 0), (0, 0, 0)))):
            with self.assertRaises(ValueError):
                backend.plan(W, bad, singletons(3), (), policy=FAST)

    def test_subnormal_squares_can_reverse_a_well_separated_ranking(self):
        h = 2.0**-74
        W = tensor(((17 * h / 32, 13 * h / 16), (17 * h / 32, 0)))
        # The two squares in the first score each round up to 2**-149.
        # The single larger square in the second score rounds down to it.
        result = backend.plan(W, tensor(((1, 0), (0, 1))), singletons(2), (), policy=FAST)
        self.assertEqual(result.audit.fp32.replays, 1)
        self.assertEqual(result.static_order, (0, 1))
        self.assertEqual(result.losses[1], 2 * (17 * h / 32)**2)

    def test_single_joint_group_and_duplicate_order_share_one_sweep(self):
        result = backend.plan(
            tensor(((1, 1),)), tensor(((2, 1), (1, 2))), ((1, 0),), (),
            policy=FAST, candidate=(0,),
        )
        self.assertEqual(result.audit.fp32.replays, 0)
        self.assertEqual(len(result.audit.curves), 1)
        self.assertIs(result.candidate_losses, result.static_losses)
        self.assertAlmostEqual(result.losses[1], 6.0, places=5)

    def test_failed_challenger_retries_then_keeps_only_the_validated_baseline(self):
        sweep = backend._sweep_order
        args = tensor(W_A), tensor(H_A), singletons(3), (2,)

        def fail_candidate(W, H, groups, order, plan):
            if order == FLAG_A:
                raise ValueError("unreliable candidate")
            return sweep(W, H, groups, order, plan)

        with patch.object(backend, "_sweep_order", fail_candidate):
            result = backend.plan(*args, policy=FAST, candidate=FLAG_A)
        self.assertIn("candidate_curve", result.audit.fp32.replay_reason)
        self.assertIn("unreliable candidate", result.fallback_reason)
        self.assertEqual(result.order, result.static_order)
        self.assertEqual(result.fits[2].audit.dtype, torch.float64)
        close(result.fits[2].optimized_loss, 23.0)
        with patch.object(backend, "_sweep_order", side_effect=ValueError("baseline")):
            with self.assertRaisesRegex(ValueError, "baseline"):
                backend.plan(*args, policy=FAST, candidate=FLAG_A)

    def test_precision_and_autocast_restored_after_success_and_error(self):
        name = "cuda" if DEVICE.type == "cuda" else "mkldnn"
        matmul = getattr(torch.backends, name).matmul
        key = name + ".matmul"
        before = torch.backends._get_fp32_precision_state(key)[key]
        factor = backend._checked_factor
        seen = []

        def observe(matrix, tolerance):
            self.assertFalse(torch.is_autocast_enabled(DEVICE.type))
            self.assertEqual(matmul.fp32_precision, "ieee")
            seen.append(matrix.dtype)
            return factor(matrix, tolerance)

        try:
            matmul.fp32_precision = "tf32"
            with torch.autocast(DEVICE.type), patch.object(backend, "_checked_factor", observe):
                args = tensor(W_A), tensor(H_A), singletons(3), ()
                backend.plan(*args, policy=FAST, candidate=FLAG_A)
                self.assertIn(torch.float32, seen)
                self.assertTrue(torch.is_autocast_enabled(DEVICE.type))
                self.assertEqual(matmul.fp32_precision, "tf32")
                with self.assertRaises(ValueError):
                    backend.plan(args[0], -args[1], *args[2:], policy=FAST)
                self.assertTrue(torch.is_autocast_enabled(DEVICE.type))
                self.assertEqual(matmul.fp32_precision, "tf32")
        finally:
            matmul.fp32_precision = before

    def test_replay_releases_casts_and_must_fit_the_fp64_curve_budget(self):
        # FP32 peak < 96 kB on either target. All scores tie, forcing
        # replay. Three FP64 squares and the other buffers exceed 100 kB.
        W = torch.ones((1, 64), device=DEVICE, dtype=torch.float64)
        H = torch.eye(64, device=DEVICE, dtype=W.dtype)
        args = W, H, singletons(64), ()
        budget = FAST.memory._replace(host_cap_bytes=100000, gpu_cap_bytes=100000)
        policy = FAST._replace(memory=budget, rhs_width=1)
        original = backend._static_scores
        copies, attempts = [], []

        def observe(weights, moment, groups, plan):
            attempts.append(plan.precision)
            if plan.precision == "fp32":
                copies.extend((weakref.ref(weights), weakref.ref(moment)))
            else:
                self.assertEqual([ref() for ref in copies], [None, None])
                self.assertIs(weights, W)
                self.assertIs(moment, H)
            return original(weights, moment, groups, plan)

        with patch.object(backend, "_static_scores", observe), patch.object(
            backend, "_sweep_order"
        ) as sweep, self.assertRaises(MemoryError):
            backend.plan(*args, policy=policy)
        self.assertEqual(attempts, ["fp32", "fp64"])
        sweep.assert_not_called()
        tiny = budget._replace(host_cap_bytes=1, gpu_cap_bytes=1)
        with patch.object(backend, "_checked_factor") as factor, self.assertRaises(MemoryError):
            backend.plan(*args, policy=policy._replace(memory=tiny))
        factor.assert_not_called()

    def test_window_geometry_and_export_validation_keep_fp64(self):
        args = tensor(W_A), tensor(H_A), singletons(3), (2,)
        fast = backend.plan(*args, policy=FAST, window_size=3)
        full = backend.plan(*args, policy=POLICY, window_size=3)
        self.assertIsNone(full.audit.fp32)
        self.assertEqual(fast.audit.fp32.replays, 0)
        self.assertEqual(fast.audit.windows.plan.precision, "fp64")
        self.assertEqual(fast.order, full.order)
        self.assertEqual(fast.audit.validation_refits, 1)
        close(fast.audit.stored_comparisons[2], (23.0, 38 / 9))
        self.assertEqual(fast.audit.fp32.reference_dtype, torch.float64)
        self.assertEqual(fast.audit.fp32.work_dtype, torch.float32)

    def test_no_implicit_fp32_mode_on_standalone_apis(self):
        W, H = tensor(W_A), tensor(H_A)
        with self.assertRaises(ValueError):
            backend.refit(W, H, (), policy=FAST)
        with self.assertRaises(ValueError):
            backend.shared_static_order(W, H, singletons(3), policy=FAST)
        with self.assertRaises(ValueError):
            backend.sweep_losses(W, H, singletons(3), FLAG_A, policy=FAST)
        with self.assertRaises(ValueError):
            backend.plan(W, H, singletons(3), (), policy=FAST._replace(dtype=torch.float16))
