"""Sequential choices from one batch of marginal scores per active set."""

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import NamedTuple

from ._score_order import rank_scores


class GreedyPath(NamedTuple):
    order: tuple[int, ...]
    estimates: tuple[float, ...]
    evaluations: int
    rebases: Mapping[int, str]
    uncertain_ranks: tuple[int, ...]
    relative_tolerance: float

    def drift(self, losses):
        """Largest relative discrepancy with the independent full-layer sweep."""
        return max(
            abs(a - b) / max(a, b) if a or b else 0.0
            for a, b in zip(self.estimates, losses, strict=True)
        )


def greedy_path(n, interval, *, refresh, remove, score):
    """Keep live labels sorted so the static ranking policy also breaks ties here.

    A refresh solves from the original layer. A failed update can be retried
    once at the same prefix. A failed fresh solve stops the entire proposal.
    """
    live = list(range(n))
    order, uncertain, rebases = [], [], {}
    estimates = [0.0]
    evaluations = 0
    worst = 0.0
    state = None
    for rank in range(1, n + 1):
        fresh = state is None
        if fresh:
            if rank > 1:
                rebases[rank] = "scheduled"
            state = refresh(live)
        while True:
            values, tolerance = score(state)
            evaluations += len(values)
            worst = max(worst, tolerance)
            # Every extension has the same previous loss. Comparing increments
            # avoids absorbing a small difference into a large common prefix.
            if any(not math.isfinite(x) or x < 0 for x in values):
                if fresh:
                    raise ValueError(f"failed fresh greedy scores at rank {rank}")
                reason = "failed update or precision block"
            else:
                ranked, bands = rank_scores(values, tolerance)
                index = ranked[0]
                close = bool(bands) and index in bands[0]
                if fresh or not close or all(values[i] == values[index] for i in bands[0]):
                    break
                reason = "uncertain minimum"
            rebases[rank] = reason
            # Release the stale dense buffers before allocating a new factor.
            del state
            state = refresh(live)
            fresh = True

        if close:
            uncertain.append(rank)
        order.append(live.pop(index))
        total = estimates[-1] + values[index]
        if not math.isfinite(total):
            raise ValueError("greedy loss outside FP64 range")
        estimates.append(total)
        state = remove(state, index) if live and rank % interval else None
    return GreedyPath(tuple(order), tuple(estimates), evaluations, MappingProxyType(rebases),
                      tuple(uncertain), worst)
