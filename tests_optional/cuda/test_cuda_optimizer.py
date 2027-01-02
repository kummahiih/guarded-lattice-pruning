"""Real CPU/CUDA parity. Run explicitly on the designated GPU desktop."""

from collections import Counter
from contextlib import nullcontext
import json
import platform
import unittest

import torch

from _cuda_evidence import CUDA, DenseOps, capture_cuda
from guarded_lattice_pruning import torch_backend as backend
from guarded_lattice_pruning.gpu_memory import MemoryPolicy


CPU = torch.device("cpu")
FP64, FP32 = torch.float64, torch.float32
H_A = ((4, 0, 5), (0, 3, 0), (5, 0, 9))


def tensor(values):
    return torch.as_tensor(values, dtype=FP64, device=CPU)


def policy(device):
    memory = MemoryPolicy(
        free_gpu_bytes=torch.cuda.mem_get_info(CUDA)[0] if device == CUDA else 0,
        device_reserve_bytes=512 << 20, solver_bytes=32 << 20,
        host_workspace_bytes=2 << 20, gpu_cap_bytes=256 << 20, host_cap_bytes=256 << 20,
    )
    return backend.TorchPolicy(str(device), memory, chunk_rows=32, rhs_width=16,
                               stage_from_cpu=device == CUDA)


def close(actual, expected, *, fast=False):
    a, b = tensor(actual), tensor(expected)
    rtol, atol = (1e-5, 1e-7) if fast else (1e-9, 1e-11)
    torch.testing.assert_close(a, b, rtol=rtol, atol=atol)
    return (a - b).abs().max().item() if a.numel() else 0.0


def moderate_layer():
    # 256 valid rows with mean outer product I + 11^T/128. Mask one
    # nonzero padding row in each half, crossing the 32-row tile boundary.
    eye = torch.eye(128, dtype=FP64, device=CPU)
    padding = torch.full((1, 128), 9.0, dtype=FP64, device=CPU)
    mask = torch.arange(129, device=CPU) < 128
    rows = (16 * eye, eye.new_full(eye.shape, 1 / 8))
    batches = tuple((torch.cat((x, padding)), mask) for x in rows)
    groups = tuple((g, g + 64) for g in range(64))
    scales = tuple((16 + (17 * g + 11) % 64) / 32 for g in range(64))
    v = tensor([(16 + o // 2) / 32 for o in range(32)])
    left = v[:, None] * tensor(scales)
    right = left.clone()
    right[1::2].neg_()
    return torch.cat((left, right), dim=1), eye + 1 / 128, groups, batches, scales, v


class CudaOptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.version.cuda or not torch.cuda.is_available():
            raise RuntimeError("GPU-11 requires real CUDA execution on cuda:0")
        print("GPU-11", platform.python_version(), torch.__version__, torch.version.cuda,
              torch.cuda.get_device_name(CUDA), flush=True)
        cls.drift = {label: Counter() for label in ("fp64", "fp32", "fp32_vs_fp64")}

    @classmethod
    def tearDownClass(cls):
        print("GPU-11 max absolute deviations", json.dumps(cls.drift, sort_keys=True))

    def _compare(self, label, reference, trial):
        a, outputs_a = reference
        b, outputs_b = trial
        self.assertEqual((a.static_order, a.candidate_order, a.order, a.audit.sources),
                         (b.static_order, b.candidate_order, b.order, b.audit.sources))
        self.assertEqual(a.fits.keys(), b.fits.keys())

        def check(name, actual, expected, *, fast=False):
            delta = close(actual, expected, fast=fast)
            self.drift[label][name] = max(self.drift[label][name], delta)

        for field in ("static_losses", "candidate_losses", "losses"):
            if getattr(a, field) is None:
                self.assertIsNone(getattr(b, field))
            else:
                check("curves", getattr(b, field), getattr(a, field), fast=label != "fp64")
        for rank, expected in a.fits.items():
            fit = b.fits[rank]
            self.assertEqual(fit.retained, expected.retained)
            cast = fit.weights.dtype != expected.weights.dtype
            check("weights", fit.weights, expected.weights, fast=cast)
            check("raw", fit.raw_loss, expected.raw_loss, fast=cast)
            check("optimized", fit.optimized_loss, expected.optimized_loss, fast=cast)
            check("forward", outputs_b[rank], outputs_a[rank], fast=cast)

    def _reconstruct(self, fit, returned, probe):
        # Compare the padded operator on the target with a compact host
        # forward pass. Check both errors independently on the original H.
        padded = probe.new_zeros(self.W.shape)
        cols = list(fit.retained)
        padded[:, cols] = fit.weights.double()
        output = (probe @ padded.T + fit.bias).cpu()
        close(output, self.probe[:, cols] @ returned.weights.double().T + self.bias)
        residual = self.W - padded.cpu()
        raw = ((residual @ self.H) * residual).sum()
        close(fit.raw_loss, raw)
        close(fit.optimized_loss, raw + fit.damping * residual.square().sum())
        return output

    def _greedy(self, W, H, groups, base):
        with DenseOps(W.device) as steps:
            proposal = backend.greedy_order(W, H, groups, policy=base, rebase_interval=2)
        steps.require(FP64, "linalg_solve_triangular", "addmm_", "mm")
        self.assertEqual(proposal.audit.device, W.device)
        self.assertEqual(proposal.audit.decisions, 5)
        self.assertEqual(proposal.audit.rebases, {3: "scheduled", 5: "scheduled"})
        self.assertFalse(proposal.audit.uncertain_ranks)
        self.assertEqual(proposal.order, (0, 3, 2, 1, 4))
        close(proposal.losses, (0, 4, 10, 335 / 16, 26, 124))
        return proposal.order

    def _run(self, device, dtype, *, groups, budgets, candidate=None, guard="two_pass",
             window_size=None, batches=None, greedy=False, veto=()):
        base = policy(device)
        measure = batches is not None and device == CUDA and dtype == FP64
        export = dtype if batches is not None else FP64
        with capture_cuda() if measure else nullcontext() as stats:
            W, bias = self.W.to(device), self.bias.to(device)
            damping = 0.0
            if batches is None:
                H = self.H.to(device)
            else:
                with DenseOps(device) as calibration:
                    moment = backend.calibration_moment(iter(batches), policy=base, damping=1 / 16)
                H, damping = moment.raw, moment.damping
                self.assertEqual((H.device, H.dtype, moment.audit.valid_rows), (device, FP64, 256))
                self.assertEqual(calibration.counts[FP64, "addmm_"], 10)
                transferred = 258 * (128 * 8 + 1) if device == CUDA else 0
                self.assertEqual(moment.audit.transfer_bytes, transferred)

            if greedy:
                candidate = self._greedy(W, H, groups, base)

            with DenseOps(device) as ops:
                plan = backend.plan(
                    W, H, groups, budgets, policy=base._replace(dtype=dtype),
                    bias=bias, damping=damping, export_dtype=export, candidate=candidate,
                    guard=guard, window_size=window_size,
                )
            self.assertEqual(set(plan.fits), set(budgets))
            returned = {}
            for rank, fit in plan.fits.items():
                self.assertEqual((fit.audit.device, fit.audit.dtype), (device, FP64))
                self.assertEqual((fit.weights.device, fit.weights.dtype), (device, export))
                self.assertEqual(fit.bias.device, device)
                returned[rank] = fit._replace(weights=fit.weights.cpu(), bias=fit.bias.cpu())

        if measure:
            stats["input_bytes"] = transferred + W.nbytes + bias.nbytes
            stats["fit_bytes"] = sum(f.weights.nbytes + f.bias.nbytes for f in returned.values())
            print("GPU-11 CUDA FP64", json.dumps(stats, sort_keys=True), flush=True)
        close(H.cpu(), self.H)
        audit = plan.audit
        final = FP64 if veto else dtype
        self.assertIsNone(plan.fallback_reason)
        self.assertIsNone(audit.export_veto_rank)
        self.assertEqual(audit.guard, guard)
        self.assertEqual(audit.vetoed_ranks, veto)
        self.assertEqual(audit.rechecked_ranks, veto)
        distinct = plan.candidate_order not in (None, plan.static_order)
        self.assertEqual(len(audit.curves), 2 if distinct else 1)
        for stage in (audit, audit.scores, *audit.curves):
            self.assertEqual((stage.device, stage.dtype), (device, final))
        ops.require(dtype, "linalg_cholesky_ex", "linalg_solve_triangular", "mm")
        ops.require(FP64, "linalg_solve_triangular", "addmm_")
        if batches is not None:
            ops.require(dtype, "bmm")
        if window_size is not None:
            ops.require(FP64, "bmm")
            self.assertFalse(audit.windows.fallbacks)
            self.assertEqual(audit.windows.subsets, 8)
        else:
            self.assertEqual(plan.candidate_order, candidate)
        if dtype == FP32:
            reason = "uncertain FP32 losses" if veto else None
            self.assertEqual(audit.fp32.device, device)
            self.assertEqual(audit.fp32.replay_reason, reason)
            self.assertEqual(audit.fp32.uncertain_ranks, veto)
            self.assertEqual(audit.fp32.order, plan.static_order)
            self.assertEqual(len(audit.fp32.curves), len(audit.curves))
            for stage in (audit.fp32.scores, *audit.fp32.curves):
                self.assertEqual((stage.device, stage.dtype), (device, FP32))
        else:
            self.assertIsNone(audit.fp32)
        probe = self.probe.to(device)
        outputs = {}
        for rank, fit in returned.items():
            deleted = {i for g in plan.order[:rank] for i in groups[g]}
            self.assertEqual(fit.retained, tuple(i for i in range(len(H)) if i not in deleted))
            self.assertEqual(fit.damping, damping)
            self.assertTrue(torch.equal(fit.bias, self.bias))
            close(fit.optimized_loss, plan.losses[rank], fast=final == FP32 or export == FP32)
            outputs[rank] = self._reconstruct(plan.fits[rank], fit, probe)
        return plan._replace(fits=returned), outputs

    def _paired(self, W, H, *, groups=None, budgets=None, **options):
        self.W, self.H = tensor(W), tensor(H)
        self.bias = torch.arange(1, len(W) + 1, dtype=FP64, device=CPU) / 8
        self.probe = torch.cat((self.H, self.H.new_full((1, len(H)), 1 / 8)))
        if groups is None:
            groups = tuple((i,) for i in range(len(H)))
        if budgets is None:
            budgets = tuple(range(len(groups) + 1))
        results = {}
        for dtype, label in ((FP64, "fp64"), (FP32, "fp32")):
            for device in (CPU, CUDA):
                result = self._run(device, dtype, groups=groups, budgets=budgets, **options)
                results[device, dtype] = result
                if dtype == FP32:
                    self._compare("fp32_vs_fp64", results[device, FP64], result)
            self._compare(label, results[CPU, dtype], results[CUDA, dtype])
        return results[CPU, FP64][0]

    def test_static_and_supplied_orders_with_both_guards(self):
        static = self._paired(((1, 1, 1),), H_A)
        self.assertEqual(static.order, (0, 2, 1))
        self.assertIsNone(static.candidate_losses)
        close(static.losses, (0, 11 / 9, 23, 26))
        for guard, expected in (("segment", (0, 2, 1)), ("two_pass", (0, 1, 2))):
            plan = self._paired(((1, 1, 1),), H_A, candidate=(1, 0, 2), guard=guard)
            self.assertEqual(plan.static_order, static.order)
            self.assertEqual(plan.order, expected)
            close(plan.static_losses, static.losses)
            close(plan.candidate_losses, (0, 3, 38 / 9, 26))
            close(plan.losses[2], 23 if guard == "segment" else 38 / 9)

    def test_conditional_windows(self):
        H = tuple(row + (0,) for row in H_A) + ((0, 0, 0, 1),)
        plan = self._paired(((1, 1, 1, 1),), H, window_size=2)
        self.assertEqual(plan.candidate_order, (3, 0, 2, 1))
        self.assertEqual(plan.static_order, plan.candidate_order)
        close(plan.losses, (0, 1, 20 / 9, 24, 27))

    def test_greedy_challenger(self):
        H = ((6, 5, 2, 0, 0), (5, 16, 12, 0, 0), (2, 12, 16, 0, 0),
             (0, 0, 0, 24, 24), (0, 0, 0, 24, 32))
        plan = self._paired(((1, 1, -1, 1, 1),), H, greedy=True)
        self.assertEqual(plan.static_order, (0, 1, 3, 2, 4))
        self.assertEqual(plan.order, (0, 3, 2, 1, 4))
        close(plan.losses, (0, 4, 10, 335 / 16, 26, 124))

    def test_tied_gain_replay_and_veto(self):
        H = ((2, 0, 1), (0, 4.5, 0), (1, 0, 1))
        plan = self._paired(((1, 1, 1),), H, candidate=(2, 1, 0), veto=(2,))
        self.assertEqual(plan.order, (2, 0, 1))
        close(plan.losses[2], 5.0)

    def test_streamed_grouped_layer(self):
        W, H, groups, batches, scales, v = moderate_layer()
        order = tuple(sorted(range(64), key=scales.__getitem__))
        # Warm the actual solver and allocator even when running only this test.
        backend.plan(W.to(CUDA), H.to(CUDA), groups, (17,), policy=policy(CUDA))
        plan = self._paired(W, H, groups=groups, batches=batches, budgets=(0, 17, 48, 64),
                            candidate=order[::-1])
        self.assertEqual(plan.static_order, order)
        self.assertEqual(plan.order, order)

        # The effective metric is (136 I + 11^T)/128. Each surviving
        # coefficient absorbs the deleted row sum divided by 136 + k.
        def loss(deleted):
            s = [scales[g] for g in deleted]
            k = 128 - 2 * len(s)
            return 2 * v.square().sum().item() * (17/16) * (
                sum(x * x for x in s) + sum(s)**2 / (136 + k)
            )

        for device in (CPU, CUDA):
            metric = H + torch.eye(128, dtype=FP64, device=CPU) / 16
            with DenseOps(device) as ops:
                scores = backend.shared_static_order(W.to(device), metric.to(device), groups,
                                                     policy=policy(device))
            ops.require(FP64, "bmm", "linalg_solve_triangular")
            self.assertEqual(scores.order, order)
            close(scores.scores, [loss((g,)) for g in range(64)])
        for labels, losses in ((order, plan.losses), (order[::-1], plan.candidate_losses)):
            close(losses, [loss(labels[:r]) for r in range(65)])
        for rank, fit in plan.fits.items():
            cols = list(fit.retained)
            correction = W[:, [i for g in order[:rank] for i in groups[g]]].sum(dim=1)
            close(fit.weights, W[:, cols] + correction[:, None] / (136 + len(cols)))

    def test_low_cap_rejects_before_factorization(self):
        W, H = tensor(((1, 1, 1),)).to(CUDA), tensor(H_A).to(CUDA)
        base = policy(CUDA)
        tiny = base._replace(memory=base.memory._replace(gpu_cap_bytes=1, solver_bytes=0))
        with DenseOps(CUDA) as ops, self.assertRaisesRegex(MemoryError, "GPU process cap"):
            backend.plan(W, H, ((0,), (1,), (2,)), (2,), policy=tiny)
        self.assertFalse(ops.counts)


class RequiredSuite(unittest.TestSuite):
    def run(self, result, debug=False):
        before = len(result.skipped)
        super().run(result, debug)
        if len(result.skipped) != before:
            raise RuntimeError("a required CUDA test was skipped")
        return result


def load_tests(loader, tests, pattern):
    if tests.countTestCases() != 6:
        raise RuntimeError("expected all six GPU-11 checks")
    return RequiredSuite(tests)
