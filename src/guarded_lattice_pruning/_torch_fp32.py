"""One optional, disposable FP32 pass over an original FP64 layer."""

from typing import NamedTuple

import torch

from . import torch_backend as backend
from ._numerical_guard import screen_comparisons
from ._stage_timer import stage
from ._torch_windows import window_proposal


class FP32Audit(NamedTuple):
    """Only compact diagnostics survive promotion. No working tensors escape."""

    device: torch.device
    reference_dtype: torch.dtype
    work_dtype: torch.dtype
    order: tuple[int, ...] | None = None
    scores: backend.ScoreAudit | None = None
    curves: tuple[backend.CurveAudit, ...] = ()
    uncertain_ranks: tuple[int, ...] = ()
    conflicting_ranks: tuple[int, ...] = ()
    replay_reason: str | None = None

    @property
    def replays(self):
        return int(self.replay_reason is not None)


def comparison_policy(curves, numerical):
    """Use the worst conditioning allowance across distinct sweeps."""
    floor = max(curve.relative_tolerance / curve.rcond for curve in curves)
    effective = numerical._replace(relative_tolerance=max(floor, numerical.relative_tolerance))
    effective.validate()
    return effective, floor


def _plans(W, metric, groups, policy):
    # Both original tensors stay live. Count their FP32 copies as fresh
    # allocations against both the process cap and device free space.
    d, outputs = len(metric), len(W)
    reference = (W.numel() + metric.numel()) * W.element_size()
    work = backend._reserve(policy, W.device, resident=reference)._replace(dtype=torch.float32)
    scores = backend._score_plan(outputs, d, groups, work, W.device, ())
    curve = backend._plan(
        "curve", d, outputs, work, W.device, precision="fp32",
        group_width=len(groups[0]), rhs_width=work.rhs_width, state=8 * (8 * d + 32),
    )
    return scores, curve


def try_fp32(W, metric, groups, proposal, policy, window_size, numerical):
    """Retry the whole comparison on any uncertainty, never just one order.

    W and metric are FP64. The caller has already checked the raw moment
    and applied any requested damping in FP64. Return before retrying so
    neither scratch tensors nor exception tracebacks span both passes.
    """
    report = FP32Audit(W.device, W.dtype, torch.float32)
    step = "workspace"
    try:
        score_plan, curve_plan = _plans(W, metric, groups, policy)
        step = "scores"
        with stage("scores"):
            weights, moment = W.float(), metric.float()
            scores = backend._static_scores(weights, moment, groups, score_plan)
        report = report._replace(order=scores.order, scores=scores.audit)
        if scores.audit.uncertain_groups:
            return None, report._replace(replay_reason="uncertain FP32 scores")
        # Relative error bands do not apply to subnormal scores. Even a
        # nonzero sum of rounded squares can reverse the order here.
        tiny = torch.finfo(weights.dtype).tiny
        if any(value < tiny for value in scores.scores):
            return None, report._replace(replay_reason="zero or subnormal FP32 score")

        windows = None
        if window_size is not None:
            step = "windows"
            # Conditional determinants and their logs always use FP64.
            copies = (weights.numel() + moment.numel()) * weights.element_size()
            with stage("windows"):
                proposal, windows = window_proposal(
                    W, metric, groups, scores.order, window_size,
                    backend._reserve(policy, W.device, resident=copies),
                )

        step = "static_curve"
        with stage(step):
            baseline = backend._sweep_order(weights, moment, groups, scores.order, curve_plan)
        report = report._replace(curves=(baseline.audit,))
        candidate = None
        if proposal == scores.order:
            candidate = baseline
        elif proposal is not None:
            step = "candidate_curve"
            with stage(step):
                candidate = backend._sweep_order(weights, moment, groups, proposal, curve_plan)
            report = report._replace(curves=(baseline.audit, candidate.audit))

        step = "comparison"
        with stage("audit"):
            effective, floor = comparison_policy(report.curves, numerical)
            if candidate is not None and candidate is not baseline:
                close, conflicts = screen_comparisons(
                    baseline.order, candidate.order, baseline.losses, candidate.losses,
                    effective, floor,
                )
                report = report._replace(uncertain_ranks=close, conflicting_ranks=conflicts)
                if conflicts:
                    return None, report._replace(replay_reason="conflicting FP32 common masks")
                if close:
                    return None, report._replace(replay_reason="uncertain FP32 losses")
        return (scores, baseline, proposal, candidate, None, windows), report
    except (ValueError, RuntimeError, MemoryError, OverflowError) as error:
        return None, report._replace(replay_reason=f"FP32 pass failed during {step} ({error})")
