"""Exhaustive exact filtration for small groups of input coordinates."""

from collections.abc import Sequence
from fractions import Fraction
from itertools import combinations, pairwise
from math import prod

from ._linalg import exact_matrices, factor_spd
from .geometry import coordinates, validate_groups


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
    if len(groups) > 8:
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
