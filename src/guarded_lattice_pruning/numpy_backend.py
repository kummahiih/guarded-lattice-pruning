"""Optional FP64 calibration and fixed-bias refitting for a reviewed NumPy CPU.

Pass calibration_moment(batches).raw to refit(W, H, deleted, damping=eta).
The raw moment is reusable across masks and damping choices. Import this module
only in the numerical profile. The exact package has no dependency on it.
"""

from collections.abc import Mapping
from contextlib import contextmanager
import math
from numbers import Real
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from ._fp64_plan import check_workspace, plan_sweeps, score_tiles
from ._numerical_guard import NumericalPolicy
from ._score_order import rank_scores
from .geometry import coordinates, validate_groups
from .reconstruction import _partition


_EPS = float(np.finfo(np.float64).eps)
_DEFAULT_CAP = 1 << 30


class Moment(NamedTuple):
    raw: np.ndarray
    valid_rows: int


class RefitAudit(NamedTuple):
    """Relative cutoffs and diagnostics for the full metric and retained solve."""

    raw_rank: int
    rank_tolerance: float
    reciprocal_condition: float
    min_relative_pivot: float
    symmetry_error: float
    residual_norm: float
    backward_error: float
    tolerance: float


class Fit(NamedTuple):
    retained: tuple[int, ...]
    weights: np.ndarray
    raw_loss: float
    optimized_loss: float
    damping: float
    audit: RefitAudit


def _matrix(values, name):
    matrix = np.asarray(values)
    if matrix.ndim != 2 or not matrix.shape[1]:
        raise ValueError(f"{name} must be a matrix with positive width")
    if matrix.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numeric data")
    return matrix


def _finite(values, name):
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite {name}")
    return values


def calibration_moment(batches, *, chunk_rows=256) -> Moment:
    """Return the uncentered mean of outer products over a stream of matrices.

    Each batch contains only valid post-activation rows. Accumulate before
    advancing the iterator, widening even FP32 inputs before multiplication.
    Singular moments are collectible. The rank check belongs to refit.
    """
    if type(chunk_rows) is not int:
        raise TypeError("chunk_rows must be an integer")
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")

    total = None
    count = 0
    for batch in batches:
        rows = _matrix(batch, "activations")
        width = rows.shape[1]
        if total is None:
            total = np.zeros((width, width), dtype=np.float64)
        elif width != len(total):
            raise ValueError("inconsistent activation width")
        with np.errstate(over="ignore", invalid="ignore"):
            for start in range(0, len(rows), chunk_rows):
                tile = rows[start:start + chunk_rows].astype(np.float64, copy=False)
                _finite(tile, "activation")
                total += tile.T @ tile
        count += len(rows)
    if not count:
        raise ValueError("at least one activation row is required")
    _finite(total, "moment sum")
    total /= count
    return Moment(total, count)


@contextmanager
def _checked_arithmetic():
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            yield
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("unreliable FP64 arithmetic or factorization") from exc


def _layer(W, H, damping):
    if isinstance(damping, bool) or not isinstance(damping, Real):
        raise TypeError("damping must be a real number")
    try:
        eta = float(damping)
    except OverflowError as exc:
        raise ValueError("damping outside FP64 range") from exc
    if not math.isfinite(eta) or damping < 0 or (damping and not eta):
        raise ValueError("damping must be finite and nonnegative in FP64")

    weights = _matrix(W, "W")
    raw = _matrix(H, "H")
    width = weights.shape[1]
    if not len(weights) or raw.shape != (width, width):
        raise ValueError("expected nonempty m-by-d weights and a d-by-d moment")
    return weights, raw, eta


def _symmetric(raw, tolerance):
    # Measure skew before symmetric cleanup, relative to the data's own scale.
    scale = np.max(np.abs(raw))
    if not scale:
        raise ValueError("degenerate zero moment")
    skew = float(np.max(np.abs(raw - raw.T)) / scale)
    if skew > tolerance:
        raise ValueError(f"moment is not symmetric (relative error {skew:g})")
    if skew:
        raw = raw * 0.5 + raw.T * 0.5

    return raw, skew


def _spectrum(raw, damping, tolerance, rank_tol):
    # A shift moves every eigenvalue by eta. Check raw PSD separately so
    # damping cannot disguise an indefinite input as a valid Gram matrix.
    spectrum = _finite(np.linalg.eigvalsh(raw), "moment spectrum")
    low, high = spectrum[0], spectrum[-1]
    if high <= 0 or low < -tolerance * high:
        raise ValueError("raw moment must be positive semidefinite")
    raw_rank = int(np.count_nonzero(spectrum > rank_tol * high))
    rcond = float((low + damping) / (high + damping))
    if rcond <= rank_tol:
        raise ValueError(
            f"unsupported rank or conditioning (raw rank {raw_rank}, "
            f"rcond {rcond:g}, cutoff {rank_tol:g})"
        )

    return raw_rank, rcond


def _cholesky(matrix, tolerance):
    factor = _finite(np.linalg.cholesky(matrix), "Cholesky factor")
    smallest = np.min(factor.diagonal())
    pivot = float(smallest ** 2 / np.max(matrix.diagonal()))
    if smallest <= 0 or not math.isfinite(pivot) or pivot <= tolerance:
        raise ValueError("unreliable Cholesky pivot")
    return factor, pivot


def _check_solve(block, stored, rhs, tolerance):
    # Check each RHS separately so a large column cannot hide a bad solve.
    residual = np.max(np.abs(block @ stored - rhs), axis=0)
    scale = (np.linalg.norm(block, ord=np.inf) * np.max(np.abs(stored), axis=0)
             + np.max(np.abs(rhs), axis=0))
    _finite(scale, "residual scale")
    # With a zero RHS and zero adjustment the residual is exactly zero.
    errors = residual / np.where(scale == 0, 1.0, scale)
    error = float(np.max(_finite(errors, "backward error")))
    if error > tolerance:
        raise ValueError(f"unreliable solve (backward error {error:g})")
    return float(np.max(residual)), error


def _solve(weights, metric, retained, removed, tolerance):
    original = weights[:, retained]
    if not retained or not removed:
        return original, 0.0, 0.0

    # Solve for the adjustment to W_T. Forming H[T, :] @ W.T directly
    # could lose the contribution of the deleted columns to rounding.
    block = metric[np.ix_(retained, retained)]
    rhs = metric[np.ix_(retained, removed)] @ weights[:, removed].T
    _finite(rhs, "right hand side")
    fitted = _finite(original + np.linalg.solve(block, rhs).T, "solution")

    residual, error = _check_solve(block, (fitted - original).T, rhs, tolerance)
    return fitted, residual, error


def _objectives(difference, raw, eta):
    """Measure the zero-padded residual of the actual stored fit."""
    raw_loss = float(np.sum((difference @ raw) * difference))
    optimized = raw_loss
    if eta:
        optimized += float(np.sum((math.sqrt(eta) * difference) ** 2))
    if not math.isfinite(optimized) or raw_loss < 0:
        raise ValueError("unreliable residual loss")
    return raw_loss, optimized


def refit(W, H, deleted, *, damping=0.0) -> Fit:
    """Fit retained columns in original order on H + damping * I.

    H is the raw, uncentered moment. Bias is unchanged. Check the entire
    shifted metric, including for empty and full deletion. Abstain with
    ValueError at reciprocal condition <= sqrt(FP64 epsilon) or worse than
    the dimension-scaled roundoff threshold. Use the same relative cutoff
    to report numerical rank on H. No automatic shift or pseudoinverse.

    Symmetry and per-output solve backward errors must be <= 64*d*epsilon.
    The audit includes the largest absolute equation residual and smallest
    squared Cholesky diagonal relative to the largest diagonal of the metric.
    """
    weights, raw, eta = _layer(W, H, damping)
    retained, removed = _partition(len(raw), deleted)
    tolerance = 64 * len(raw) * _EPS
    cutoff = max(math.sqrt(_EPS), tolerance)
    with _checked_arithmetic():
        weights = _finite(weights.astype(np.float64, copy=False), "weights")
        raw = _finite(raw.astype(np.float64, copy=False), "moment")
        raw, skew = _symmetric(raw, tolerance)
        rank, rcond = _spectrum(raw, eta, tolerance, cutoff)
        metric = raw.copy()
        metric.flat[::len(raw) + 1] += eta
        pivot = _cholesky(metric, tolerance)[1]
        fitted, residual, error = _solve(weights, metric, retained, removed, tolerance)
        difference = weights.copy()
        difference[:, retained] -= fitted
        raw_loss, optimized = _objectives(difference, raw, eta)

    audit = RefitAudit(rank, cutoff, rcond, pivot, skew, residual, error, tolerance)
    return Fit(retained, fitted, raw_loss, optimized, eta, audit)


class PassAudit(NamedTuple):
    """One full Cholesky per pass. The spectrum check is an optional extra."""

    workspace_bytes: int
    min_relative_pivot: float
    reciprocal_condition: float
    relative_tolerance: float
    spectrum_check: bool
    uncertain_groups: tuple[tuple[int, ...], ...] = ()
    uncertain_ranks: tuple[int, ...] = ()


class StaticScores(NamedTuple):
    order: tuple[int, ...]
    scores: tuple[float, ...]
    audit: PassAudit


class LossCurve(NamedTuple):
    order: tuple[int, ...]
    losses: tuple[float, ...]
    fits: Mapping[int, Fit]
    audit: PassAudit


def _triangular(lower, rhs, *, transpose=False):
    """Solve with the existing factor by substitution, without an LU refactor."""
    result = rhs.copy()
    matrix = lower
    if transpose:
        matrix = lower.T[::-1, ::-1]
        result = result[::-1]
    # Use matrix products for the already completed panels. NumPy's generic
    # solve would factor the entire triangular system for each right hand side.
    for start in range(0, len(matrix), 64):
        stop = min(start + 64, len(matrix))
        if start:
            result[start:stop] -= matrix[start:stop, :start] @ result[:start]
        for i in range(start, stop):
            if i > start:
                result[i] -= matrix[i, start:i] @ result[start:i]
            result[i] /= matrix[i, i]
    return _finite(result[::-1] if transpose else result, "triangular solution")


def _eigenvalue_floor(lower):
    """Bound the smallest eigenvalue of L L.T using two comparison solves.

    Replacing off-diagonal entries by negative magnitudes bounds the absolute
    inverse of each triangular factor. Applying both bounds to ones bounds
    the maximum absolute row sum of the inverse, without constructing it.
    """
    v = np.ones(len(lower))
    with np.errstate(over="ignore", invalid="ignore"):
        for i, row in enumerate(lower):
            v[i] = (1 + np.abs(row[:i]) @ v[:i]) / row[i]
        for i in reversed(range(len(lower))):
            v[i] = (v[i] + np.abs(lower[i + 1:, i]) @ v[i + 1:]) / lower[i, i]
    return 1.0 / float(v.max()) if np.isfinite(v).all() else 0.0


def _pass_factor(raw, eta, outputs, workspace):
    tolerance = 64 * len(raw) * _EPS
    cutoff = max(math.sqrt(_EPS), tolerance)
    raw, skew = _symmetric(raw, tolerance)
    metric = raw.copy()
    metric.flat[::len(raw) + 1] += eta
    lower, pivot = _cholesky(metric, tolerance)

    # A lower bound above eta certifies positive raw eigenvalues in exact
    # arithmetic. When inconclusive, use the direct evaluator's rank policy.
    floor = _eigenvalue_floor(lower)
    ceiling = np.linalg.norm(metric, ord=np.inf)
    check = bool(floor <= eta + cutoff * ceiling)
    if check:
        rank, rcond = _spectrum(raw, eta, tolerance, cutoff)
    else:
        rank, rcond = len(raw), float(floor / ceiling)
    relative = 64 * max(len(raw), outputs) * _EPS / rcond
    if not 0 <= relative < 1:
        raise ValueError("unreliable FP64 comparison tolerance")
    audit = PassAudit(workspace, pivot, rcond, relative, check)
    fit_audit = RefitAudit(rank, cutoff, rcond, pivot, skew, 0., 0., tolerance)
    return raw, metric, lower, audit, fit_audit


def _score_blocks(weights, lower, groups, tolerance):
    d = weights.shape[1]
    b = len(groups[0])
    if len(groups) == 1:
        yield float(np.sum((weights @ lower) ** 2))
        return

    # Limit the solve to whole groups, never a full identity. Each group
    # needs only the matching Gram block of Z = L^-1 E_J.
    for batch in score_tiles(groups):
        ids = coordinates(batch, range(len(batch)))
        rhs = np.zeros((d, len(ids)))
        rhs[ids, np.arange(len(ids))] = 1.
        z = _triangular(lower, rhs)
        _check_solve(lower, z, rhs, tolerance)
        for j, group in enumerate(batch):
            columns = z[:, j * b:(j + 1) * b]
            precision = _finite(columns.T @ columns, "precision block")
            target = weights[:, group].T
            if b == 1:
                if precision[0, 0] <= 0:
                    raise ValueError("invalid scalar precision")
                solved = target / math.sqrt(precision[0, 0])
            else:
                block, _ = _cholesky(precision, tolerance)
                solved = _triangular(block, target)
                _check_solve(block, solved, target, tolerance)
            yield float(np.sum(solved ** 2))


def shared_static_order(
    W, H, groups, *, damping=0.0, max_workspace_bytes=_DEFAULT_CAP,
) -> StaticScores:
    """Rank joint deletion scores on raw H plus explicit damping.

    One full factor serves all groups. Scores keep original label order.
    Within each reported uncertainty band, use the original group IDs.
    """
    weights, raw, eta = _layer(W, H, damping)
    groups = validate_groups(groups, len(raw))
    size = check_workspace(weights.shape, groups, max_workspace_bytes)
    with _checked_arithmetic():
        weights = _finite(weights.astype(np.float64, copy=False), "weights")
        raw = _finite(raw.astype(np.float64, copy=False), "moment")
        _, _, lower, audit, fit_audit = _pass_factor(raw, eta, len(weights), size)
        scores = tuple(_score_blocks(weights, lower, groups, fit_audit.tolerance))
        for group, score in zip(groups, scores, strict=True):
            if score == 0 and np.any(weights[:, group]):
                raise ValueError("nonzero group score underflow")
        order, uncertain = rank_scores(scores, audit.relative_tolerance)
        return StaticScores(order, scores, audit._replace(uncertain_groups=uncertain))


def _prefix_fit(weights, raw, metric, lower, perm, p, eta, audit):
    """Solve for V - W_T with the leading triangle of the shared factor."""
    fitted = weights[:, :p].copy()
    if 0 < p < len(perm):
        # Form the normal RHS before either triangular solve. This preserves
        # cancellations that can be lost when summing transformed columns.
        rhs = metric[:p, p:] @ weights[:, p:].T
        block = lower[:p, :p]
        intermediate = _triangular(block, rhs)
        fitted += _triangular(block, intermediate, transpose=True).T
        residual, error = _check_solve(
            metric[:p, :p], (fitted - weights[:, :p]).T, rhs, audit.tolerance,
        )
        audit = audit._replace(residual_norm=residual, backward_error=error)

    difference = weights.copy()
    difference[:, :p] -= fitted
    raw_loss, optimized = _objectives(difference, raw, eta)
    kept = perm[:p]
    return Fit(tuple(sorted(kept)), fitted[:, np.argsort(kept)], raw_loss, optimized, eta, audit)


def _sweep_order(weights, raw, eta, groups, order, budgets, size):
    perm = coordinates(groups, reversed(order))
    b = len(groups[0])
    weights = weights[:, perm]
    raw, metric, lower, audit, fit_audit = _pass_factor(
        raw[np.ix_(perm, perm)], eta, len(weights), size,
    )
    # Each deleted prefix is a tail in this order. Adding from the tail
    # preserves small losses that disappear when subtracting large totals.
    energy = np.sum((weights @ lower) ** 2, axis=0)
    tails = _finite(np.cumsum(energy[::-1])[b - 1::b], "prefix losses")
    nonzero = np.any(weights.reshape(len(weights), len(groups), b), axis=(0, 2))
    if np.any((tails == 0) & nonzero[::-1]):
        raise ValueError("nonzero prefix loss underflow")
    losses = (0., *tails.tolist())
    uncertain = tuple(
        r for r in range(1, len(losses))
        if losses[r] - losses[r - 1] <= audit.relative_tolerance * losses[r]
    )
    fits = {}
    for r in budgets:
        fit = _prefix_fit(weights, raw, metric, lower, perm, len(perm) - r * b, eta, fit_audit)
        if not math.isclose(fit.optimized_loss, losses[r], rel_tol=audit.relative_tolerance):
            raise ValueError("stored fit disagrees with prefix energy")
        fits[r] = fit
    audit = audit._replace(uncertain_ranks=uncertain)
    return LossCurve(order, losses, MappingProxyType(fits), audit)


def sweep_orders(
    W, H, groups, orders, budgets=(), *, damping=0.0, max_workspace_bytes=_DEFAULT_CAP,
) -> tuple[LossCurve, ...]:
    """Score each distinct order once, sharing results for duplicate orders.

    Budgets count deleted groups. Only requested ranks have compact fits.
    The memory cap covers planned numeric buffers across the whole request.
    """
    weights, raw, eta = _layer(W, H, damping)
    groups = validate_groups(groups, len(raw))
    orders, requested, size = plan_sweeps(
        weights.shape, groups, orders, budgets, max_workspace_bytes,
    )
    distinct = dict.fromkeys(orders)
    with _checked_arithmetic():
        weights = _finite(weights.astype(np.float64, copy=False), "weights")
        raw = _finite(raw.astype(np.float64, copy=False), "moment")
        for order in distinct:
            distinct[order] = _sweep_order(weights, raw, eta, groups, order, requested, size)
    return tuple(distinct[order] for order in orders)


def sweep_losses(
    W, H, groups, order, budgets=(), *, damping=0.0, max_workspace_bytes=_DEFAULT_CAP,
) -> LossCurve:
    """Return all optimized losses and only the requested fits for one order."""
    return sweep_orders(
        W, H, groups, (order,), budgets, damping=damping,
        max_workspace_bytes=max_workspace_bytes,
    )[0]


def plan(
    W, H, groups, budgets=(), *, candidate="windows", window_size=8,
    guard="two_pass", numerical=NumericalPolicy(), damping=0.0,
    export_dtype=np.float64, max_workspace_bytes=_DEFAULT_CAP,
):
    """Compare a conditional window order with the static path on the full layer.

    Pass candidate=None for static only or a permutation for a supplied order.
    Budgets count deleted groups. Losses cover all ranks in FP64. Each fits[r]
    reports losses for the actual stored weights. The audit records local
    fallbacks, rechecks, source masks and stored residuals. Numerical gains
    apply only to this layer, moment and damping and are not certified.
    """
    from ._fp64_guard import build_plan

    return build_plan(
        W, H, groups, budgets, candidate=candidate, window_size=window_size,
        guard=guard, numerical=numerical, damping=damping,
        export_dtype=export_dtype, max_workspace_bytes=max_workspace_bytes,
    )
