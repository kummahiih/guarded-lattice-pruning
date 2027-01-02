"""Optional FP64 calibration and fixed-bias refitting for a reviewed NumPy CPU.

Pass calibration_moment(batches).raw to refit(W, H, deleted, damping=eta).
The raw moment is reusable across masks and damping choices. Import this module
only in the numerical profile. The exact package has no dependency on it.
"""

import math
from numbers import Real
from typing import NamedTuple

import numpy as np

from .reconstruction import _partition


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


def _metric(raw, damping, tolerance):
    # Measure skew before symmetric cleanup, relative to the data's own scale.
    scale = np.max(np.abs(raw))
    if not scale:
        raise ValueError("degenerate zero moment")
    skew = float(np.max(np.abs(raw - raw.T)) / scale)
    if skew > tolerance:
        raise ValueError(f"moment is not symmetric (relative error {skew:g})")
    if skew:
        raw = raw * 0.5 + raw.T * 0.5

    # A shift moves every eigenvalue by eta. Check raw PSD separately so
    # damping cannot disguise an indefinite input as a valid Gram matrix.
    spectrum = _finite(np.linalg.eigvalsh(raw), "moment spectrum")
    low, high = spectrum[0], spectrum[-1]
    if high <= 0 or low < -tolerance * high:
        raise ValueError("raw moment must be positive semidefinite")
    rank_tol = max(math.sqrt(np.finfo(np.float64).eps), tolerance)
    raw_rank = int(np.count_nonzero(spectrum > rank_tol * high))
    rcond = float((low + damping) / (high + damping))
    if rcond <= rank_tol:
        raise ValueError(
            f"unsupported rank or conditioning (raw rank {raw_rank}, "
            f"rcond {rcond:g}, cutoff {rank_tol:g})"
        )

    metric = raw.copy()
    metric.flat[::len(raw) + 1] += damping
    factor = _finite(np.linalg.cholesky(metric), "moment factor")
    pivot = float(np.min(factor.diagonal()) ** 2 / np.max(metric.diagonal()))
    return raw, metric, raw_rank, rank_tol, rcond, pivot, skew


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

    # Audit the adjustment actually stored, separately for each output.
    # A large output must not hide a failed solve in another column.
    stored = (fitted - original).T
    residual = np.max(np.abs(block @ stored - rhs), axis=0)
    scale = (np.linalg.norm(block, ord=np.inf) * np.max(np.abs(stored), axis=0)
             + np.max(np.abs(rhs), axis=0))
    _finite(scale, "residual scale")
    # With a zero RHS and zero adjustment the residual is exactly zero.
    errors = residual / np.where(scale == 0, 1.0, scale)
    error = float(np.max(_finite(errors, "backward error")))
    if error > tolerance:
        raise ValueError(f"unreliable solve (backward error {error:g})")
    return fitted, float(np.max(residual)), error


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
    retained, removed = _partition(width, deleted)
    tolerance = 64 * width * np.finfo(np.float64).eps
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            weights = _finite(weights.astype(np.float64, copy=False), "weights")
            raw = _finite(raw.astype(np.float64, copy=False), "moment")
            raw, metric, rank, cutoff, rcond, pivot, skew = _metric(raw, eta, tolerance)
            fitted, residual, error = _solve(weights, metric, retained, removed, tolerance)

            # Evaluate the actual compact fit, zero-padded in raw coordinates.
            difference = weights.copy()
            difference[:, retained] -= fitted
            raw_loss = float(np.sum((difference @ raw) * difference))
            optimized = raw_loss
            if eta:
                optimized += float(np.sum((math.sqrt(eta) * difference) ** 2))
            if not math.isfinite(optimized) or raw_loss < 0:
                raise ValueError("unreliable residual loss")
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("unreliable FP64 refit") from exc

    audit = RefitAudit(rank, cutoff, rcond, pivot, skew, residual, error, tolerance)
    return Fit(retained, fitted, raw_loss, optimized, eta, audit)
