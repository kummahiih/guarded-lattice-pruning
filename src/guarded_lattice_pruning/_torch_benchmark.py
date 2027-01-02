"""One isolated GPU-12 pair, imported only by the optional desktop runner."""

from collections import Counter
import math
import os
import subprocess
from time import perf_counter

import torch

from . import torch_backend as backend
from ._benchmark_memory import preflight
from ._benchmark_report import STAGES, Sample, paired
from .gpu_memory import MemoryPolicy


CPU, CUDA = torch.device("cpu"), torch.device("cuda:0")
FP64, FP32 = torch.float64, torch.float32
ETA = 1 / 16


def _process_gpu_bytes():
    # Separate from allocator peaks. Keep only the current process's usage.
    try:
        result = subprocess.run(
            ["/usr/bin/nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            timeout=3, capture_output=True, check=True, text=True,
        )
        sizes = [int(size) for pid, size in (row.split(",") for row in result.stdout.splitlines())
                 if pid.strip() == str(os.getpid())]
        return sum(sizes) * (1 << 20) if sizes else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _batches(d):
    # d independent basis rows and one common row give H = I + J/(64d).
    for start in range(0, d, 256):
        tile = torch.zeros((min(256, d - start), d), dtype=FP64, device=CPU)
        tile.diagonal(offset=start).fill_(math.sqrt(d + 1))
        yield tile
    yield torch.full((1, d), math.sqrt((d + 1) / (64 * d)), dtype=FP64, device=CPU)


class Layer:
    def __init__(self, d, outputs, workload):
        self.d = d
        n = d // 16
        self.groups = tuple(tuple(range(i, i + 16)) for i in range(0, d, 16))
        self.budgets = {"score": (), "one": (n // 2,), "two": (n // 4, n // 2)}[workload]
        self.H = None
        if not self.budgets:
            self.H = torch.full((d, d), 1 / (64 * d), dtype=FP64, device=CPU)
            self.H.diagonal().add_(1)

        rng = torch.Generator(device=CPU).manual_seed(1201)
        self.bias = torch.linspace(-1, 1, outputs, dtype=FP64, device=CPU)
        self.W = torch.empty((outputs, d), dtype=FP64, device=CPU)
        self.W.bernoulli_(.5, generator=rng).mul_(2).sub_(1)
        scales = torch.exp2((torch.arange(n, device=CPU, dtype=FP64) - (n - 1) / 2) / 32)
        self.W.mul_(scales.repeat_interleave(16) / math.sqrt(outputs))
        # Change the norm product but preserve total energy in group one.
        # Windows swap the first pair and the guard should reject this swap.
        self.W[:, 16:24].mul_(.5)
        self.W[:, 24:32].mul_(math.sqrt(1.75))
        self.order = tuple(range(n))
        self.proposal = (1, 0) + self.order[2:] if self.budgets else None

        # Independent rank-one reference. For k retained columns, each
        # coefficient absorbs the deleted row sum divided by 68d + k.
        blocks = self.W.view(outputs, n, 16)
        self.sums = blocks.sum(2)
        self.energy = blocks.square().sum((0, 2))
        self.den = 68 * d + d - 16 * torch.arange(1, n + 1, dtype=FP64, device=CPU)

    def curve(self, order):
        ids = list(order)
        coupling = self.sums[:, ids].cumsum(1).square().sum(0) / self.den
        return (1 + ETA) * (self.energy[ids].cumsum(0) + coupling)

    def check(self, plan, returned, target, dtype):
        audit = plan.audit
        if plan.fallback_reason or audit.vetoed_ranks or audit.export_veto_rank is not None:
            raise ValueError(f"guard fallback or veto: {plan.fallback_reason}, "
                             f"{audit.vetoed_ranks}, export {audit.export_veto_rank}")
        if audit.windows and audit.windows.fallbacks:
            raise ValueError(f"window fallback: {next(iter(audit.windows.fallbacks.values()))}")
        if (plan.static_order != self.order or plan.candidate_order != self.proposal
                or plan.order != self.order or set(returned) != set(self.budgets)):
            raise ValueError("unexpected order or requested fits")
        if self.budgets and (not audit.windows or len(audit.curves) != 2):
            raise ValueError("missing conditional proposal or sweep")
        if (audit.fp32 is not None) != (dtype == FP32):
            raise ValueError("missing or unexpected precision audit")
        replay = audit.fp32.replay_reason if audit.fp32 else None
        final = FP64 if replay else dtype
        for stage in (audit, audit.scores, *audit.curves):
            if (stage.device, stage.dtype) != (target, final):
                raise ValueError("unexpected optimizer device or precision")

        errors = Counter()

        def compare(key, actual, reference, reduced=False):
            actual = torch.as_tensor(actual, device=CPU, dtype=FP64)
            reference = torch.as_tensor(reference, device=CPU, dtype=FP64)
            rtol, atol = (1e-5, 1e-7) if reduced else (1e-9, 1e-11)
            if actual.shape != reference.shape or not torch.allclose(
                    actual, reference, rtol=rtol, atol=atol):
                raise ValueError(f"{key} mismatch against analytic reference")
            delta = (actual - reference).abs()
            if key != "weight_abs":
                delta /= reference.abs()
            errors[key] = max(errors[key], delta.max().item())

        expected = self.curve(self.order)
        curves = [(plan.static_losses, expected), (plan.losses, expected)]
        if self.budgets:
            curves.append((plan.candidate_losses, self.curve(self.proposal)))
        for losses, values in curves:
            if losses[0] != 0:
                raise ValueError("nonzero initial loss")
            compare("curve_rel", losses[1:], values, final == FP32)
        for rank, (weights, bias) in returned.items():
            fit = plan.fits[rank]
            start = rank * 16
            if (fit.retained != tuple(range(start, self.d)) or not torch.equal(bias, self.bias)
                    or fit.weights.device != target or fit.weights.dtype != FP64):
                raise ValueError("unexpected retained IDs, bias, device or storage precision")
            correction = self.sums[:, :rank].sum(1) / self.den[rank - 1]
            for i in range(0, len(weights), 256):
                rows = slice(i, i + 256)
                compare("weight_abs", weights[rows], self.W[rows, start:] + correction[rows, None])
            norm = self.energy[:rank].sum() + (self.d - start) * correction.square().sum()
            optimum = expected[rank - 1]
            compare("raw_rel", fit.raw_loss, optimum - ETA * norm)
            compare("opt_rel", fit.optimized_loss, optimum)
        return errors, replay


def _run(layer, base, dtype, profile):
    target = torch.device(base.device)
    gpu = target == CUDA

    def stamp():
        if not profile:
            return 0
        if gpu:
            torch.cuda.synchronize(target)
        return perf_counter()

    if gpu:
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(target)
        torch.cuda.reset_peak_memory_stats(target)
    start = perf_counter()
    if gpu:
        start_event.record()
    W, bias = layer.W.to(target), layer.bias.to(target)
    H = None if layer.H is None else layer.H.to(target)
    staged = stamp()
    if H is None:
        moment = backend.calibration_moment(_batches(layer.d), policy=base, damping=ETA)
        H = moment.raw
        if moment.audit.valid_rows != layer.d + 1 or H.device != target:
            raise ValueError("incorrect calibration coverage")
    calibrated = stamp()
    result = backend.plan(
        W, H, layer.groups, layer.budgets, policy=base._replace(dtype=dtype),
        window_size=2 if layer.budgets else None, guard="two_pass",
        bias=bias, damping=ETA, export_dtype=FP64, profile=profile,
    )
    planned = stamp()
    returned = {r: (fit.weights.cpu(), fit.bias.cpu()) for r, fit in result.fits.items()}
    if gpu:
        end_event.record()
        torch.cuda.synchronize(target)
    end = perf_counter()
    sample = Sample(end - start)
    if gpu:
        sample = Sample(end - start, start_event.elapsed_time(end_event),
                        torch.cuda.max_memory_allocated(target),
                        torch.cuda.max_memory_reserved(target))

    # Keep the exported tensors live for one independent, untimed snapshot.
    snapshot = _process_gpu_bytes() if profile and gpu else None
    # Check every invocation outside the clock. Only scalar evidence leaves it.
    errors, replay = layer.check(result, returned, target, dtype)
    stages = {}
    if profile:
        stages.update(result.audit.stage_seconds)
        stages["input"] = staged - start
        stages["calibration"] = calibrated - staged if layer.budgets else 0
        stages["return"] = end - planned
    return sample, errors, replay, stages, snapshot


@torch.inference_mode()
def measure(width, outputs, workload, precision, repeats, available_host):
    if not torch.version.cuda or not torch.cuda.is_available():
        raise RuntimeError("an actual CUDA device is required")
    torch.cuda.set_device(CUDA)
    free, _ = torch.cuda.mem_get_info(CUDA)
    limits = preflight(width, outputs, free_gpu=free, available_host=available_host)
    if limits.reasons:
        return dict(status="declined", reason=", ".join(limits.reasons))

    memory = MemoryPolicy(free_gpu_bytes=free, device_reserve_bytes=1 << 30,
                          context_bytes=512 << 20, solver_bytes=512 << 20,
                          allocator_bytes=1 << 30, host_workspace_bytes=2 << 30)
    policies = {d: backend.TorchPolicy(str(d), memory, chunk_rows=256, rhs_width=256,
                                       stage_from_cpu=d == CUDA) for d in (CPU, CUDA)}
    dtype = {"fp64": FP64, "fp32": FP32}[precision]
    layer = Layer(width, outputs, workload)
    samples = {CPU: [], CUDA: []}
    worst = Counter()
    replays = {CPU: Counter(), CUDA: Counter()}
    profiles = {}
    process_gpu_bytes = None
    # Start with CPU, then alternate which side goes first in each pair.
    # Run synchronized stage diagnostics only after the clean timings.
    for index in range(repeats + 2):
        diagnostic = index == repeats + 1
        for device in ((CUDA, CPU) if index % 2 else (CPU, CUDA)):
            sample, errors, reason, stages, snapshot = _run(
                layer, policies[device], dtype, diagnostic,
            )
            for name, value in errors.items():
                worst[name] = max(worst[name], value)
            if diagnostic:
                profiles[device] = stages
                if device == CUDA:
                    process_gpu_bytes = snapshot
            else:
                samples[device].append(sample)
            if reason:
                replays[device][reason] += 1
    summary = paired(samples[CPU], samples[CUDA])
    summary.update(status="measured", errors=dict(worst), process_gpu_bytes=process_gpu_bytes,
                   replay_counts=[dict(replays[d]) for d in (CPU, CUDA)],
                   stages_ms=[[1000 * profiles[d].get(name, 0) for name in STAGES]
                              for d in (CPU, CUDA)])
    return summary
