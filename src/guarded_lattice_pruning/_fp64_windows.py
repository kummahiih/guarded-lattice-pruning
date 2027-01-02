"""Numerical, restricted refinements of consecutive static windows."""

from itertools import combinations
import math
from typing import NamedTuple

import numpy as np

from .geometry import coordinates


class Window(NamedTuple):
    static_order: tuple[int, ...]
    order: tuple[int, ...]
    fallback_reason: str | None


def _flat_edge(weights, block, columns, previous, current):
    """Recognize independent, identical contributions within this edge.

    Coupling to later groups does not affect a principal minor. Insist on
    matching input blocks and column scales, since distinct inputs can
    produce identical rounded logarithms.
    """
    added = current - previous
    reference = columns[min(added)]
    for label in added:
        ids = columns[label]
        others = coordinates(columns, current - {label})
        if np.any(block[np.ix_(ids, others)]):
            return False
        if not np.array_equal(block[np.ix_(ids, ids)], block[np.ix_(reference, reference)]):
            return False
        if not np.array_equal(np.abs(weights[:, ids]), np.abs(weights[:, reference])):
            return False
    return True


def _costs(weights, block, columns):
    # Scale before squaring and add log norms instead of forming D H D.
    peaks = np.max(np.abs(weights), axis=0)
    if np.any(peaks == 0):
        raise ValueError("zero weight column")
    log_norms = np.log(peaks) + 0.5 * np.log(np.sum((weights / peaks) ** 2, axis=0))

    costs = [[(0., ())]]
    for rank in range(1, len(columns) + 1):
        values = []
        for mask in combinations(columns, rank):
            ids = coordinates(columns, mask)
            minor = block[np.ix_(ids, ids)]
            pivots = np.linalg.cholesky(minor).diagonal()
            cutoff = 64 * len(ids) * np.finfo(float).eps * minor.diagonal().max()
            if not np.isfinite(pivots).all() or pivots.min() <= math.sqrt(cutoff):
                raise ValueError("unreliable conditional pivot")
            values.append((math.fsum(np.log(pivots) + log_norms[list(ids)]), mask))
        costs.append(values)
    return costs


def _refine(weights, block, static, relative_tolerance, original):
    width = len(block) // len(static)
    columns = {
        label: tuple(range(i * width, (i + 1) * width))
        for i, label in enumerate(static)
    }
    costs = _costs(weights, block, columns)
    minima = [min(values) for values in costs]
    tol = relative_tolerance * max(len(block), max(abs(v) for v, _ in minima))

    # A rank is exposed when some price lies strictly between every
    # incoming and outgoing slope. Only ties that affect the hull matter.
    previous = set()
    order = []
    ambiguous = False
    for r, (value, mask) in enumerate(minima[1:], 1):
        lower = max((value - minima[i][0]) / (r - i) for i in range(r))
        upper = min(
            ((minima[i][0] - value) / (i - r) for i in range(r + 1, len(minima))),
            default=math.inf,
        )
        if lower - upper > tol:
            continue
        if upper - lower <= tol:
            ambiguous = True
            continue
        current = set(mask)
        if not previous < current:
            raise ValueError("conditional masks are not nested")
        if sum(v - value <= tol for v, _ in costs[r]) > 1:
            raise ValueError("unresolved conditional log costs")
        # Both conditioning and adding damping can round distinct entries
        # to the same value. Check flat edges only on untouched input blocks.
        if ambiguous:
            if original is None or not _flat_edge(weights, original, columns, previous, current):
                raise ValueError("unresolved conditional slopes")
        order.extend(sorted(current - previous))
        previous = current
        ambiguous = False
    return tuple(order)


def _window(weights, conditional, static_order, relative_tolerance, *, original=None):
    """Refine a local moment and weights in static coordinate order."""
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            order = _refine(weights, conditional, static_order, relative_tolerance, original)
    except np.linalg.LinAlgError:
        return Window(static_order, static_order, "singular conditional moment")
    except FloatingPointError:
        return Window(static_order, static_order, "unreliable conditional arithmetic")
    except ValueError as exc:
        return Window(static_order, static_order, str(exc))
    return Window(static_order, order, None)


def conditional_windows(
    weights, raw, groups, static, window_size, relative_tolerance, damping,
) -> tuple[Window, ...]:
    """Condition each validated 1–8 group window on every earlier deletion."""
    width = len(groups[0])
    perm = coordinates(groups, static)
    ordered = raw[np.ix_(perm, perm)]
    ordered.flat[::len(ordered) + 1] += damping
    starts = range(0, len(static), window_size)
    # A single forward factor supplies the Schur blocks. For the first
    # window and independent blocks, retain the input values without rounding.
    if len(starts) > 1:
        try:
            lower = np.linalg.cholesky(ordered)
        except (FloatingPointError, np.linalg.LinAlgError):
            chunks = (static[i:i + window_size] for i in starts)
            return tuple(Window(w, w, "forward factorization failed") for w in chunks)
    windows = []
    for start in starts:
        labels = static[start:start + window_size]
        span = slice(start * width, (start + len(labels)) * width)
        block = ordered[span, span]
        ids = perm[span]
        original = None
        if start and np.any(ordered[span, :span.start]):
            local = lower[span, span]
            try:
                with np.errstate(over="raise", invalid="raise"):
                    block = local @ local.T
            except FloatingPointError:
                windows.append(Window(labels, labels, "unreliable conditional arithmetic"))
                continue
        else:
            original = raw[np.ix_(ids, ids)] if damping else block
        windows.append(_window(
            weights[:, ids], block, labels, relative_tolerance, original=original,
        ))
    return tuple(windows)
