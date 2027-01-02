"""Compare compact numerical curves on the host before a shared guard scan."""

from collections.abc import Sequence
from sys import float_info
from typing import NamedTuple

from .guards import _guard_from_flags, _prefix_maxima


def _nonnegative(value, name):
    if type(value) not in (int, float):
        raise TypeError(f"{name} must be a real number")
    if not 0 <= value <= float_info.max:
        raise ValueError(f"{name} must be finite and nonnegative in FP64")


class NumericalPolicy(NamedTuple):
    """Recheck a pair of distinct masks when its absolute gap is within margin."""

    relative_tolerance: float = 0.0
    absolute_tolerance: float = 0.0

    def validate(self):
        _nonnegative(self.relative_tolerance, "relative_tolerance")
        _nonnegative(self.absolute_tolerance, "absolute_tolerance")
        if self.relative_tolerance >= 1:
            raise ValueError("relative_tolerance must be less than one")

    def margin(self, a, b):
        return self.absolute_tolerance + self.relative_tolerance * max(a, b)


class Selection(NamedTuple):
    order: tuple[int, ...]
    losses: tuple[float, ...]
    static_losses: tuple[float, ...]
    candidate_losses: tuple[float, ...] | None
    sources: tuple[str, ...]
    rechecked_ranks: tuple[int, ...]
    vetoed_ranks: tuple[int, ...]


def _curve(losses, n):
    if not isinstance(losses, Sequence):
        raise TypeError("expected a sequence of numerical losses")
    values = tuple(losses)
    if len(values) != n + 1:
        raise ValueError(f"expected {n + 1} losses for ranks 0 through {n}")
    for loss in values:
        _nonnegative(loss, "loss")
    if values[0] != 0:
        raise ValueError("loss at rank zero must be zero")
    return values


def static_selection(baseline, static_losses, candidate_losses=None):
    """Keep the validated baseline at every rank, retaining any scored alternative."""
    losses = _curve(static_losses, len(baseline))
    if candidate_losses is not None:
        candidate_losses = _curve(candidate_losses, len(baseline))
    return Selection(
        baseline, losses, losses, candidate_losses, ("static",) * len(losses), (), (),
    )


def screen_comparisons(baseline, candidate, static_losses, candidate_losses, policy, roundoff):
    """Find distinct masks needing more precision and inconsistent shared masks.

    The user can increase the guard margin, but cannot use it to excuse a
    discrepancy between two evaluations of the very same mask.
    """
    policy.validate()
    n = len(baseline)
    a = _curve(static_losses, n)
    b = _curve(candidate_losses, n)
    close, conflicts = [], []
    for r, end in enumerate(_prefix_maxima(candidate, baseline)):
        gap = abs(a[r] - b[r])
        if end == r:
            if gap > roundoff * max(a[r], b[r]):
                conflicts.append(r)
        elif gap <= policy.margin(a[r], b[r]):
            close.append(r)
    return tuple(close), tuple(conflicts)


def select(baseline, candidate, static_losses, candidate_losses, guard, policy, recheck):
    """Guard validated orders by comparing only the two masks at the same rank."""
    if guard not in ("segment", "two_pass"):
        raise ValueError("guard must be 'two_pass' or 'segment'")
    policy.validate()
    if candidate is None or candidate == baseline:
        result = static_selection(baseline, static_losses, candidate_losses)
        if candidate == baseline:
            return result._replace(candidate_losses=result.static_losses)
        return result

    n = len(baseline)
    static = list(_curve(static_losses, n))
    alternative = list(_curve(candidate_losses, n))
    safe = [False] * (n + 1)
    rechecked, vetoed = [], []
    for rank, end in enumerate(_prefix_maxima(candidate, baseline)):
        if end == rank:
            # The same loss applies even if the two sweeps rounded differently.
            alternative[rank] = static[rank]
            safe[rank] = True
            continue
        a, b = static[rank], alternative[rank]
        if abs(a - b) <= policy.margin(a, b):
            a, b = recheck(rank)
            _nonnegative(a, "rechecked static loss")
            _nonnegative(b, "rechecked candidate loss")
            static[rank], alternative[rank] = a, b
            rechecked.append(rank)
            if abs(a - b) <= policy.margin(a, b):
                vetoed.append(rank)
                continue
        safe[rank] = b < a

    order = _guard_from_flags(baseline, candidate, safe, guard)
    sources = tuple(
        "static" if end == r else "candidate"
        for r, end in enumerate(_prefix_maxima(order, baseline))
    )
    losses = tuple(
        static[r] if source == "static" else alternative[r]
        for r, source in enumerate(sources)
    )
    return Selection(
        order, losses, tuple(static), tuple(alternative), sources,
        tuple(rechecked), tuple(vetoed),
    )
