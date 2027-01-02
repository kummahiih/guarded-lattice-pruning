"""Deterministic host ordering of numerical group scores."""

import math


def rank_scores(scores: tuple[float, ...], relative_tolerance: float):
    """Report ambiguous groups while leaving the label-indexed scores intact.

    Sort numerically first. Anchor each band at its smallest score so a
    chain of small gaps cannot merge two clearly separated scores. Use the
    original group IDs within a band. A zero score ties only with zero.
    """
    if not 0 <= relative_tolerance < 1:
        raise ValueError("unreliable score tolerance")
    if any(not math.isfinite(score) or score < 0 for score in scores):
        raise ValueError("invalid group score or failed precision block solve")

    ranked = sorted(range(len(scores)), key=scores.__getitem__)
    order = []
    uncertain = []
    start = 0
    while start < len(ranked):
        anchor = scores[ranked[start]]
        stop = start + 1
        while stop < len(ranked):
            value = scores[ranked[stop]]
            if value - anchor > relative_tolerance * value:
                break
            stop += 1
        labels = sorted(ranked[start:stop])
        if len(labels) > 1:
            uncertain.append(tuple(labels))
        order.extend(labels)
        start = stop
    return tuple(order), tuple(uncertain)
