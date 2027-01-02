"""Numerical selection for one layer on its original, explicitly shifted metric."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from . import numpy_backend as backend
from ._fp64_plan import check_workspace
from ._fp64_windows import Window, conditional_windows
from ._numerical_guard import NumericalPolicy, select, static_selection
from .filtration import _MAX_GROUPS
from .geometry import coordinates, validate_groups, validate_order
from .guards import _prefix_maxima
from .planner import _requested_budgets


class PlanAudit(NamedTuple):
    """Sources cover every rank. Stored measurements cover requested ranks only."""

    guard: str
    damping: float
    export_dtype: np.dtype
    numerical: NumericalPolicy
    workspace_bytes: int
    scores: backend.PassAudit
    curves: tuple[backend.PassAudit, ...]
    windows: tuple[Window, ...]
    sources: tuple[str, ...]
    rechecked_ranks: tuple[int, ...]
    vetoed_ranks: tuple[int, ...]
    recheck_residuals: Mapping[int, tuple[float, float]]
    export_veto_rank: int | None
    stored_comparisons: Mapping[int, tuple[float, float]]
    stored_residuals: Mapping[int, float]


class NumericalPlan(NamedTuple):
    static_order: tuple[int, ...]
    candidate_order: tuple[int, ...] | None
    static_losses: tuple[float, ...]
    candidate_losses: tuple[float, ...] | None
    order: tuple[int, ...]
    losses: tuple[float, ...]
    fallback_reason: str | None
    fits: Mapping[int, backend.Fit]
    audit: PlanAudit


class _Veto(Exception):
    """Only the challenger failed. A baseline failure must propagate."""


def _store(fit, weights, raw, dtype):
    """Measure the exported coefficients, keeping the FP64 solve audit intact."""
    if dtype == np.float64:
        return fit, fit.audit.residual_norm
    with backend._checked_arithmetic():
        stored = backend._finite(fit.weights.astype(dtype), "stored coefficients")
        difference = weights.copy()
        difference[:, fit.retained] -= stored
        loss, optimized = backend._objectives(difference, raw, fit.damping)
        # Magnitude of the normal-equation residual on surviving columns.
        residual = difference @ raw[:, fit.retained]
        residual += fit.damping * difference[:, fit.retained]
        norm = float(np.max(np.abs(backend._finite(residual, "stored residual")), initial=0.))
    return fit._replace(weights=stored, raw_loss=loss, optimized_loss=optimized), norm


def _choose(weights, raw, groups, baseline, other, guard, policy, eta, residuals):
    """Replace ambiguous sweep estimates with direct fits on the same masks."""
    attempts = {}

    def direct(curve, rank):
        deleted = coordinates(groups, curve.order[:rank])
        return backend.refit(weights, raw, deleted, damping=eta)

    def recheck(rank):
        a = direct(baseline, rank)
        attempts[rank] = None
        try:
            b = direct(other, rank)
        except ValueError as exc:
            raise _Veto(f"candidate recheck at rank {rank} failed ({exc})") from exc
        residuals[rank] = a.audit.residual_norm, b.audit.residual_norm
        attempts[rank] = a.optimized_loss, b.optimized_loss
        return attempts[rank]

    try:
        return select(
            baseline.order, other.order, baseline.losses, other.losses, guard, policy, recheck,
        ), None
    except _Veto as exc:
        vetoed = tuple(
            rank for rank, pair in attempts.items()
            if pair is None or abs(pair[0] - pair[1]) <= policy.margin(*pair)
        )
        decision = static_selection(baseline.order, baseline.losses)
        return decision._replace(rechecked_ranks=tuple(attempts), vetoed_ranks=vetoed), str(exc)


def _exports(weights, raw, baseline, other, decision, dtype, numerical):
    """Check selected masks against baseline fits in the same representation."""
    fits, norms, comparisons = {}, {}, {}
    for rank, original in baseline.fits.items():
        fit, norm = _store(original, weights, raw, dtype)
        if decision.sources[rank] == "candidate":
            try:
                proposed, proposed_norm = _store(other.fits[rank], weights, raw, dtype)
                a, b = fit.optimized_loss, proposed.optimized_loss
                comparisons[rank] = a, b
                if a - b <= numerical.margin(a, b):
                    raise _Veto("unresolved or reversed stored gain")
            except (ValueError, _Veto) as exc:
                # A single replacement can break nesting. Restore the whole
                # baseline, including any earlier successful candidate exports.
                for r, base in baseline.fits.items():
                    if r not in fits or decision.sources[r] == "candidate":
                        fits[r], norms[r] = _store(base, weights, raw, dtype)
                reason = f"candidate export at rank {rank} failed ({exc})"
                return fits, norms, comparisons, rank, reason
            fit, norm = proposed, proposed_norm
        fits[rank], norms[rank] = fit, norm
    return fits, norms, comparisons, None, None


def build_plan(
    W, H, groups, budgets, *, candidate, window_size, guard, numerical, damping,
    export_dtype, max_workspace_bytes,
):
    if type(window_size) is not int:
        raise TypeError("window_size must be an integer")
    if not 1 <= window_size <= _MAX_GROUPS:
        raise ValueError(f"window_size must be between 1 and {_MAX_GROUPS}")
    if guard not in ("two_pass", "segment"):
        raise ValueError("guard must be 'two_pass' or 'segment'")
    if not isinstance(numerical, NumericalPolicy):
        raise TypeError("numerical must be a NumericalPolicy")
    numerical.validate()
    dtype = np.dtype(export_dtype)
    if export_dtype is None or dtype not in (np.float16, np.float32, np.float64):
        raise ValueError("export_dtype must be FP16, FP32 or FP64")

    weights, raw, eta = backend._layer(W, H, damping)
    groups = validate_groups(groups, len(raw))
    windows = ()
    if isinstance(candidate, str):
        if candidate != "windows":
            raise ValueError("candidate must be 'windows', a group permutation or None")
    elif candidate is not None:
        candidate = validate_order(candidate, len(groups), "candidate")
    requested = tuple(_requested_budgets(budgets, len(groups)))

    # Reserve both sets of requested fits and space for narrower exports.
    size = check_workspace(
        weights.shape, groups, max_workspace_bytes, budgets=requested,
        distinct=1 + int(candidate is not None) + int(dtype != np.float64),
    )
    options = dict(damping=eta, max_workspace_bytes=max_workspace_bytes)
    scores = backend.shared_static_order(weights, raw, groups, **options)
    baseline = backend.sweep_losses(weights, raw, groups, scores.order, requested, **options)
    decision = static_selection(scores.order, baseline.losses)
    with backend._checked_arithmetic():
        weights = weights.astype(np.float64, copy=False)
        raw, _ = backend._symmetric(
            raw.astype(np.float64, copy=False), 64 * len(raw) * backend._EPS,
        )
        if isinstance(candidate, str):
            windows = conditional_windows(
                weights, raw, groups, scores.order, window_size, scores.audit.relative_tolerance, eta,
            )
            candidate = tuple(label for window in windows for label in window.order)

    curves = (baseline.audit,)
    failure = None
    other = None
    if candidate == scores.order:
        decision = decision._replace(candidate_losses=decision.static_losses)
    elif candidate is not None:
        # Never fit a common mask twice, even if its deletion sequences differ.
        ends = _prefix_maxima(candidate, scores.order)
        distinct = tuple(r for r in requested if ends[r] != r)
        try:
            other = backend.sweep_losses(weights, raw, groups, candidate, distinct, **options)
        except ValueError as exc:
            failure = f"candidate sweep failed ({exc})"
        else:
            curves += (other.audit,)

    floor = max(curve.relative_tolerance for curve in curves)
    numerical = numerical._replace(relative_tolerance=max(floor, numerical.relative_tolerance))
    residuals = {}
    if other is not None:
        decision, failure = _choose(
            weights, raw, groups, baseline, other, guard, numerical, eta, residuals,
        )

    fits, norms, comparisons, export_veto, reason = _exports(
        weights, raw, baseline, other, decision, dtype, numerical,
    )
    selected = decision
    if export_veto is not None:
        failure = reason
        selected = static_selection(scores.order, decision.static_losses, decision.candidate_losses)

    audit = PlanAudit(
        guard, eta, dtype, numerical, size, scores.audit, curves, windows, selected.sources,
        decision.rechecked_ranks, decision.vetoed_ranks, MappingProxyType(residuals),
        export_veto, MappingProxyType(comparisons), MappingProxyType(norms),
    )
    return NumericalPlan(
        scores.order, candidate, selected.static_losses, selected.candidate_losses,
        selected.order, selected.losses, failure, MappingProxyType(fits), audit,
    )
