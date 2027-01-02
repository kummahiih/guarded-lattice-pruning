"""Exact flags for small layers and conditional windows of a static order."""

from collections.abc import Sequence
from fractions import Fraction
from itertools import combinations, pairwise
from math import prod

from ._linalg import exact_matrices, factor_spd
from .geometry import coordinates, validate_groups
from .sensitivity import _eliminate_last, shared_static_order


_MAX_GROUPS = 8


class FlagUnavailable(ValueError):
    """The exhaustive flag cannot handle this group count or column scale."""


def _scaled_determinant(H, squared_norms, columns):
    # L has unit diagonal, so the pivots of U give the principal determinant.
    lu = factor_spd(H, columns)
    return prod(lu[k][k] * squared_norms[i] for k, i in enumerate(columns))


def _exposed_ranks(minima):
    """Build the lower hull of log determinants using exact powers."""
    hull = []
    for r, delta in enumerate(minima):
        while len(hull) >= 2:
            a, h = hull[-2:]
            # Keep h only if it lies strictly below the chord from a to r.
            if minima[h] ** (r - a) < minima[a] ** (r - h) * delta ** (h - a):
                break
            hull.pop()
        hull.append(r)
    return hull


def exact_flag(
    W: Sequence[Sequence[int | Fraction]],
    H: Sequence[Sequence[int | Fraction]],
    groups: Sequence[Sequence[int]],
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...], tuple[Fraction, ...]]:
    """Return a refined deletion order, exposed masks and rank minima (Algorithm 1).

    At most eight equal-width groups may partition the columns of W. Each
    column must have positive norm and H must be symmetric positive definite.
    Masks are sorted tuples of group labels, including the empty and full
    masks. Minima cover every rank, even when the corresponding prefix of
    the order is only a refinement and need not minimize the determinant.
    """
    groups = validate_groups(groups, len(H))
    if len(groups) > _MAX_GROUPS:
        raise FlagUnavailable("exact_flag supports at most eight groups")
    W, H = exact_matrices(W, H)
    squared_norms = tuple(sum(x * x for x in column) for column in zip(*W))
    if 0 in squared_norms:
        raise FlagUnavailable("exact_flag requires nonzero weight columns")

    minima = [Fraction(1)]
    witnesses = [()]
    labels = range(len(groups))
    for rank in range(1, len(groups) + 1):
        # Lexicographic comparison keeps the first mask on a determinant tie.
        delta, witness = min(
            (_scaled_determinant(H, squared_norms, coordinates(groups, mask)), mask)
            for mask in combinations(labels, rank)
        )
        minima.append(delta)
        witnesses.append(witness)

    exposed = tuple(witnesses[r] for r in _exposed_ranks(minima))
    order = []
    for left, right in pairwise(exposed):
        previous, current = set(left), set(right)
        if not previous < current:
            raise ValueError("exposed masks must be strictly nested")
        order.extend(sorted(current - previous))
    return tuple(order), exposed, tuple(minima)


def _validate_window_size(window_size):
    if type(window_size) is not int:
        raise TypeError("window_size must be an integer")
    if not 1 <= window_size <= _MAX_GROUPS:
        raise ValueError(f"window_size must be between 1 and {_MAX_GROUPS}")


def window_order(
    W: Sequence[Sequence[int | Fraction]],
    H: Sequence[Sequence[int | Fraction]],
    groups: Sequence[Sequence[int]],
    window_size: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return a conditional deletion order and zero-based fallback window indices.

    Split the static order into disjoint windows of 1–8 groups, including
    any shorter final window. Each local flag conditions on all earlier
    windows and uses the original weight columns. A zero column keeps its
    entire window in static order.

    The refinements are exact only within their windows. Pass the order to
    plan as candidate to compare full-layer losses against the static order.
    """
    _validate_window_size(window_size)
    W, H = exact_matrices(W, H)
    groups = validate_groups(groups, len(H))
    static, _ = shared_static_order(W, H, groups)
    width = len(groups[0])

    # Store the next static coordinate last so the reverse sweep's Schur
    # update eliminates coordinates in forward static order.
    perm = coordinates(groups, static)[::-1]
    position = {column: i for i, column in enumerate(perm)}
    residual = [[H[i][j] for j in perm] for i in perm]
    order, fallbacks = [], []
    for number, start in enumerate(range(0, len(groups), window_size)):
        window = static[start:start + window_size]
        # Local labels must break ties by original ID, even on a flat edge.
        labels = sorted(window)
        columns = coordinates(groups, labels)
        indices = tuple(position[i] for i in columns)
        local_H = tuple(tuple(residual[i][j] for j in indices) for i in indices)
        local_W = tuple(tuple(row[i] for i in columns) for row in W)
        local_groups = tuple(range(i, i + width) for i in range(0, len(columns), width))
        try:
            local_order, _, _ = exact_flag(local_W, local_H, local_groups)
        except FlagUnavailable:
            # The window size is capped, so only a zero scale is unavailable.
            order.extend(window)
            fallbacks.append(number)
        else:
            order.extend(labels[i] for i in local_order)

        # Every refinement reaches the same deleted set at the boundary.
        if start + window_size < len(groups):
            for column in coordinates(groups, window):
                _eliminate_last(residual, position[column])
    return tuple(order), tuple(fallbacks)
