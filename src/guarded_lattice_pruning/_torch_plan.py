"""Tensor stages for one static path and at most one supplied challenger."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

import torch

from . import torch_backend as backend
from ._numerical_guard import NumericalPolicy, select, static_selection
from ._stage_timer import stage, stage_timer
from ._torch_windows import WindowAudit, window_proposal
from .filtration import _validate_window_size
from .geometry import coordinates, validate_groups, validate_order
from .planner import _requested_budgets


class PlanAudit(NamedTuple):
    device: torch.device
    dtype: torch.dtype
    export_dtype: torch.dtype
    damping: float
    guard: str
    numerical: NumericalPolicy
    scores: backend.ScoreAudit
    curves: tuple[backend.CurveAudit, ...]
    sources: tuple[str, ...]
    rechecked_ranks: tuple[int, ...]
    vetoed_ranks: tuple[int, ...]
    export_veto_rank: int | None
    stored_comparisons: Mapping[int, tuple[float, float]]
    output_refits: int
    validation_refits: int
    stage_seconds: Mapping[str, float]
    windows: WindowAudit | None


class TensorPlan(NamedTuple):
    static_order: tuple[int, ...]
    candidate_order: tuple[int, ...] | None
    static_losses: tuple[float, ...]
    candidate_losses: tuple[float, ...] | None
    order: tuple[int, ...]
    losses: tuple[float, ...]
    fallback_reason: str | None
    fits: Mapping[int, backend.Refit]
    audit: PlanAudit


class _ChallengerFailed(Exception):
    """Only errors from the competing path may fall back to static."""


def _challenger(operation, function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except (ValueError, RuntimeError, MemoryError) as error:
        raise _ChallengerFailed(f"{operation} failed ({error})") from error


def _reserve(policy, device, *, resident=0, host=0):
    """Charge tensors retained across calls to the individual stage planners."""
    memory = policy.memory
    if device.type == "cpu":
        host += resident
    else:
        memory = memory._replace(other_model_bytes=memory.other_model_bytes + resident)
    memory = memory._replace(host_workspace_bytes=memory.host_workspace_bytes + host)
    return policy._replace(memory=memory)


def _score_paths(W, H, groups, proposal, policy, damping, bias, window_size):
    device = W.device
    extra = 0 if bias is None else bias.numel() * bias.element_size()
    if bias is not None and not backend._read(backend._finite(bias)):
        raise ValueError("nonfinite bias")
    if damping:
        extra += H.numel() * H.element_size()
    policy = _reserve(policy, device, resident=extra)
    metric = H
    if damping:
        # Keep raw H for refits and check it before applying the shift.
        # The shifted copy is a fresh allocation during this preflight.
        backend._plan(
            "curve", len(H), len(W), policy, device, group_width=len(groups[0]),
            resident_inputs=("weights",), rhs_width=policy.rhs_width,
            state=8 * (8 * len(H) + 32),
        )
        backend._check_layer(W, H)
        backend._checked_factor(H, 64 * len(H) * torch.finfo(W.dtype).eps)
        metric = H.clone()
        metric.diagonal().add_(damping)

    with stage("scores"):
        scores = backend.shared_static_order(W, metric, groups, policy=policy)
    with stage("static_curve"):
        baseline = backend.sweep_losses(W, metric, groups, scores.order, policy=policy)
    candidate = None
    failure = None
    windows = None
    if window_size is not None:
        try:
            with stage("windows"):
                proposal, windows = _challenger(
                    "window proposal", window_proposal, W, metric, groups, scores.order,
                    window_size, policy,
                )
        except _ChallengerFailed as error:
            # A failed forward factor leaves no validated conditional blocks.
            failure = str(error)
            proposal = scores.order
            count = (len(groups) + window_size - 1) // window_size
            reasons = MappingProxyType(dict.fromkeys(range(count), failure))
            windows = WindowAudit(window_size, reasons, 0, 0, None, None, None)
    if proposal == scores.order:
        candidate = baseline
    elif proposal is not None:
        # Separate calls preserve the baseline even if the second sweep fails.
        try:
            with stage("candidate_curve"):
                candidate = _challenger(
                    "candidate sweep", backend.sweep_losses, W, metric, groups,
                    proposal, policy=policy,
                )
        except _ChallengerFailed as error:
            failure = str(error)
    return scores, baseline, proposal, candidate, failure, windows


class _Fits:
    """Refit original coordinates on demand without retaining sweep factors."""

    def __init__(self, W, H, groups, policy, damping, bias, export_dtype):
        self.W, self.H, self.groups = W, H, groups
        self.policy, self.damping, self.bias = policy, damping, bias
        self.export_dtype = export_dtype
        self.calls = 0
        self.kept_bytes = 0
        self.fits = {}
        self.comparisons = {}
        self.export_veto_rank = None

    def _fit(self, order, rank, dtype):
        self.calls += 1
        return backend.refit(
            self.W, self.H, coordinates(self.groups, order[:rank]),
            policy=_reserve(self.policy, self.W.device, resident=self.kept_bytes),
            bias=self.bias, damping=self.damping, export_dtype=dtype,
        )

    def compare(self, baseline, candidate, rank):
        with stage("validation"):
            a = self._fit(baseline, rank, torch.float64).optimized_loss
            b = _challenger(
                f"candidate recheck at rank {rank}", self._fit, candidate, rank, torch.float64,
            ).optimized_loss
            return a, b

    def _checked_export(self, baseline, selection, rank, numerical):
        # Only the scalar loss survives a baseline validation refit. Both
        # objectives are measured on the weights in their actual storage dtype.
        a = selection.static_losses[rank]
        if self.export_dtype != torch.float64:
            with stage("validation"):
                a = self._fit(baseline, rank, self.export_dtype).optimized_loss
        fit = _challenger(
            f"candidate export at rank {rank}", self._fit,
            selection.order, rank, self.export_dtype,
        )
        b = fit.optimized_loss
        self.comparisons[rank] = a, b
        if a - b <= numerical.margin(a, b):
            raise _ChallengerFailed(f"unresolved or reversed stored gain at rank {rank}")
        return fit

    def export(self, requested, baseline, selection, numerical):
        for rank in requested:
            if rank in self.fits:
                continue
            if selection.sources[rank] == "candidate":
                try:
                    fit = self._checked_export(baseline, selection, rank, numerical)
                except _ChallengerFailed:
                    self.export_veto_rank = rank
                    raise
            else:
                fit = self._fit(baseline, rank, self.export_dtype)
            self.fits[rank] = fit
            self.kept_bytes += fit.weights.numel() * fit.weights.element_size()

    def discard_candidate(self, sources):
        for rank in tuple(self.fits):
            if sources[rank] == "candidate":
                weights = self.fits.pop(rank).weights
                self.kept_bytes -= weights.numel() * weights.element_size()


def _decide(baseline, candidate, guard, numerical, fits):
    if candidate is None:
        return static_selection(baseline.order, baseline.losses), None

    attempted = {}

    def recheck(rank):
        attempted[rank] = None
        attempted[rank] = fits.compare(baseline.order, candidate.order, rank)
        return attempted[rank]

    try:
        decision = select(
            baseline.order, candidate.order, baseline.losses, candidate.losses,
            guard, numerical, recheck,
        )
    except _ChallengerFailed as error:
        # Preserve evidence from earlier ranks even if the last check failed.
        vetoed = tuple(
            rank for rank, pair in attempted.items()
            if pair is None or abs(pair[0] - pair[1]) <= numerical.margin(*pair)
        )
        decision = static_selection(baseline.order, baseline.losses)
        return decision._replace(rechecked_ranks=tuple(attempted), vetoed_ranks=vetoed), str(error)
    return decision, None


def build_plan(
    W, H, groups, budgets, *, policy, candidate, guard, numerical, damping,
    bias, export_dtype, profile, window_size,
):
    device = backend._target(policy)
    if type(profile) is not bool:
        raise TypeError("profile must be a boolean")
    if guard not in ("two_pass", "segment"):
        raise ValueError("guard must be 'two_pass' or 'segment'")
    if export_dtype not in (torch.float64, torch.float32):
        raise ValueError("export_dtype must be FP64 or FP32")
    if not isinstance(numerical, NumericalPolicy):
        raise TypeError("numerical must be a NumericalPolicy")
    numerical.validate()
    damping = backend._damping(damping)
    _, d = backend._layer_shape(W, H, device, policy.dtype, bias)
    groups = validate_groups(groups, d)
    n = len(groups)
    if window_size is not None:
        _validate_window_size(window_size)
        if candidate is not None:
            raise ValueError("supply either a candidate or a window_size")
    if candidate is not None:
        candidate = validate_order(candidate, n, "candidate")
    requested = _requested_budgets(budgets, n)
    # Reserve compact host data across stages. The caller budgets Python
    # container overhead and any unrelated model state in MemoryPolicy.
    policy = _reserve(policy, device, host=8 * (8 * (n + 1) + 2 * len(requested)))

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    with (
        stage_timer(sync if profile else None) as seconds,
        torch.autocast(device.type, enabled=False),
    ):
        with stage("preparation"):
            scores, baseline, candidate, alternative, failure, windows = _score_paths(
                W, H, groups, candidate, policy, damping, bias, window_size,
            )
        curves = (baseline.audit,)
        if alternative is not None and alternative is not baseline:
            curves += (alternative.audit,)

        # The comparison threshold is local to each pair of masks. Include
        # a conditioning-based FP64 floor, independent of fixture tolerances.
        floor = max(curve.relative_tolerance / curve.rcond for curve in curves)
        numerical = numerical._replace(relative_tolerance=max(floor, numerical.relative_tolerance))
        numerical.validate()
        fits = _Fits(W, H, groups, policy, damping, bias, export_dtype)
        with stage("guard"):
            choice, veto = _decide(baseline, alternative, guard, numerical, fits)
        failure = failure or veto
        selected = choice
        with stage("exports"):
            try:
                fits.export(requested, baseline.order, choice, numerical)
            except _ChallengerFailed as error:
                failure = str(error)
                selected = static_selection(
                    baseline.order, choice.static_losses, choice.candidate_losses,
                )
            if selected is not choice:
                # A switch at one rank can invalidate the rest of the path.
                # Keep existing static fits and replace all competing masks.
                fits.discard_candidate(choice.sources)
                fits.export(requested, baseline.order, selected, numerical)

    audit = PlanAudit(
        device, W.dtype, export_dtype, damping, guard, numerical, scores.audit,
        curves, selected.sources, choice.rechecked_ranks, choice.vetoed_ranks,
        fits.export_veto_rank, MappingProxyType(fits.comparisons), len(fits.fits),
        fits.calls - len(fits.fits), MappingProxyType(seconds), windows,
    )
    return TensorPlan(
        baseline.order, candidate, selected.static_losses, selected.candidate_losses,
        selected.order, selected.losses, failure, MappingProxyType(fits.fits), audit,
    )
