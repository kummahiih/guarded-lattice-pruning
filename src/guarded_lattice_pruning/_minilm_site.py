"""One frozen-teacher FFN comparison, independent of the model framework."""

from math import fsum
from typing import NamedTuple

import numpy as np

from . import numpy_backend as backend
from ._fp64_guard import _store
from ._fp64_plan import check_workspace
from ._fp64_windows import conditional_windows
from .guards import _guard_from_flags, _prefix_maxima
from .minilm_preflight import TrialPlan


class SelectionCounts(NamedTuple):
    """FP64 path statistics across all ranks, counted once per site and guard."""

    distinct: int
    ties: int
    wins: int
    reachable_wins: int
    accepted_wins: int
    gain_per_accepted: float | None
    missed_gain: float
    mean_gain: float


class SiteFit(NamedTuple):
    retained: tuple[int, ...]
    weights: np.ndarray
    calibration_loss: float
    validation_loss: float
    optimized_loss: float
    fallback_reason: str | None
    export_veto_rank: int | None
    selection: SelectionCounts | None
    audit: backend.RefitAudit
    stored_residual: float
    rechecked_ranks: tuple[int, ...]
    window_fallbacks: tuple[tuple[int, str], ...]


def _counts(path):
    if path.candidate_losses is None:
        return None
    ends = _prefix_maxima(path.candidate_order, path.static_order)
    distinct = {i for i, end in enumerate(ends) if i != end}
    gains = tuple(a - b for a, b in zip(path.static_losses, path.candidate_losses, strict=True))
    # Close distinct pairs have been directly rechecked and unresolved pairs vetoed.
    wins = {i for i in distinct if gains[i] > 0}.difference(path.audit.vetoed_ranks)
    safe = tuple(i == end or i in wins for i, end in enumerate(ends))
    reachable = _guard_from_flags(path.static_order, path.candidate_order, safe, "two_pass")
    prefixes = _prefix_maxima(reachable, path.static_order)
    accepted = {i for i in wins if path.audit.sources[i] == "candidate"}
    total = fsum(gains[i] for i in accepted)
    return SelectionCounts(
        len(distinct), sum(gains[i] == 0 for i in distinct), len(wins),
        sum(prefixes[i] != i for i in wins), len(accepted),
        total / len(accepted) if accepted else None,
        fsum(gains[i] for i in wins - accepted), total / len(gains),
    )


def _greedy(weights, raw, groups, damping, first):
    # Refit against the original teacher, then rerank every surviving coordinate.
    deleted = [first]
    while len(deleted) < len(groups):
        fit = backend.refit(weights, raw, deleted, damping=damping)
        live = fit.retained
        scores = backend.shared_static_order(
            fit.weights, raw[np.ix_(live, live)], groups[:len(live)], damping=damping,
        )
        deleted.append(live[scores.order[0]])
    return tuple(deleted)


def _raw_fits(W, H, groups, static, candidate, ranks, eta):
    # Even a permutation of the same solve can change a last bit before
    # casting. Fit common ranks in one static sweep and only the rest in
    # the candidate sweep, preserving regressions at every distinct mask.
    ends = _prefix_maxima(candidate, static)
    fits, residuals = {}, {}
    for order, requested in (
        (static, tuple(r for r in ranks if ends[r] == r)),
        (candidate, tuple(r for r in ranks if ends[r] != r)),
    ):
        if requested:
            curve = backend.sweep_losses(W, H, groups, order, requested, damping=eta)
            for rank in requested:
                fits[rank], residuals[rank] = _store(curve.fits[rank], W, H, np.float32)
            del curve
    return fits, residuals


def site_fits(weights, calibration, validation, plan: TrialPlan, arm: str) -> dict[int, SiteFit]:
    """Fit every distinct retained width of one arm in a shared layer pass."""
    return _site_fits(weights, calibration, validation, plan, arm, plan.budgets.deleted_groups(1))


def site_fit(weights, calibration, validation, plan: TrialPlan, arm: str, width: int) -> SiteFit:
    """Choose one export by retained width. Both moments are unshifted means.

    Every guarded call checks all planned casts before returning a single fit.
    Raw arms never replace a regression with a guarded or static result.
    """
    d = plan.budgets.original_width
    if type(width) is not int or d - width not in plan.budgets.deleted_groups(1):
        raise ValueError("unplanned retained width")
    return _site_fits(weights, calibration, validation, plan, arm, (d - width,))[width]


def _site_fits(weights, calibration, validation, plan, arm, requested):
    d = plan.budgets.original_width
    ranks = plan.budgets.deleted_groups(1)
    if arm == "greedy":
        if d > 64:
            raise ValueError("recomputed greedy is limited to 64 fixture channels")
    elif arm not in plan.arms:
        raise ValueError("unknown trial arm")
    W, H, eta = backend._layer(weights, calibration, plan.damping)
    _, V, _ = backend._layer(W, validation, 0)
    if len(H) != d or calibration is validation or np.shares_memory(H, V):
        raise ValueError("expected separate calibration and validation moments of planned width")
    groups = tuple((i,) for i in range(d))
    family, _, guard = arm.partition("_")
    size = plan.window_size
    if type(size) is not int or not 1 <= size <= 8:
        raise ValueError("invalid trial window size")
    check_workspace(W.shape, groups, 1 << 30, distinct=3, budgets=ranks)
    with backend._checked_arithmetic():
        W = backend._finite(W.astype(np.float64, copy=False), "weights")
        H = backend._finite(H.astype(np.float64, copy=False), "calibration moment")
        H, _ = backend._symmetric(H, 64 * d * backend._EPS)

    candidate, windows = None, ()
    if arm in ("windows", "greedy") or family == "reversal":
        scores = backend.shared_static_order(W, H, groups, damping=eta)
        if arm == "greedy":
            candidate = _greedy(W, H, groups, eta, scores.order[0])
        elif family == "reversal":
            candidate = tuple(j for i in range(0, d, size)
                              for j in reversed(scores.order[i:i + size]))
        else:
            with backend._checked_arithmetic():
                windows = conditional_windows(
                    W, H, groups, scores.order, size, scores.audit.relative_tolerance, eta,
                )
            candidate = tuple(j for window in windows for j in window.order)
    elif family == "windows":
        candidate = "windows"

    if guard or arm == "static":
        path = backend.plan(
            W, H, groups, ranks, candidate=candidate, window_size=size, damping=eta,
            guard=guard or "two_pass", numerical=backend.NumericalPolicy(1e-9, 1e-11),
            export_dtype=np.float32,
        )
        fits, residuals = path.fits, path.audit.stored_residuals
        fallback, veto = path.fallback_reason, path.audit.export_veto_rank
        counts, rechecked, windows = _counts(path), path.audit.rechecked_ranks, path.audit.windows
    else:
        fits, residuals = _raw_fits(W, H, groups, scores.order, candidate, requested, eta)
        fallback, veto, counts, rechecked = None, None, None, ()

    # Never use held-out rows for ranking, refitting or deciding fallback.
    reasons = tuple((i, w.fallback_reason) for i, w in enumerate(windows) if w.fallback_reason)
    results = {}
    with backend._checked_arithmetic():
        V = backend._finite(V.astype(np.float64, copy=False), "validation moment")
        if np.any(V):
            tol = 64 * d * backend._EPS
            V, _ = backend._symmetric(V, tol)
            spectrum = backend._finite(np.linalg.eigvalsh(V), "validation spectrum")
            if spectrum[0] < -tol * spectrum[-1]:
                raise ValueError("indefinite validation moment")
        difference = np.empty_like(W)
        for rank in requested:
            fit = fits[rank]
            difference[:] = W
            difference[:, fit.retained] -= fit.weights
            validation_loss, _ = backend._objectives(difference, V, 0.)
            fit.weights.flags.writeable = False
            results[d - rank] = SiteFit(
                fit.retained, fit.weights, fit.raw_loss, validation_loss, fit.optimized_loss,
                fallback, veto, counts, fit.audit, residuals[rank], rechecked, reasons,
            )
    return results
