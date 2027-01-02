"""Recover restricted orders from compact, rank-wise log determinant data."""

from functools import lru_cache
from itertools import combinations
import math


@lru_cache(maxsize=8)
def local_masks(size):
    """The same lexicographic templates serve every window of a given size."""
    return tuple(tuple(combinations(range(size), r)) for r in range(1, size + 1))


def refine_window(labels, summary, tolerance):
    """Read (minimum, witness index, next distinct cost, status) for each rank.

    Positions in a witness refer to labels sorted by original group ID.
    Status is nonzero if *any* subset at that rank was unreliable.
    """
    labels = sorted(labels)
    masks = local_masks(len(labels))
    minima = [0.0]
    witnesses = [()]
    for choices, (low, index, runner, status) in zip(masks, summary, strict=True):
        if status == 1:
            raise ValueError("zero weight column")
        if status or not math.isfinite(low):
            raise ValueError("failed subset factor or nonfinite log determinant")
        if runner != math.inf:
            margin = tolerance * max(1.0, abs(low), abs(runner))
            if not math.isfinite(runner) or runner - low <= margin:
                raise ValueError("unresolved rank minimum")
        minima.append(low)
        witnesses.append(choices[int(index)])

    # When all subsets of each rank tie, every refinement gives ID order.
    # This includes a flat edge whose floating point slopes round differently.
    if all(row[2] == math.inf for row in summary):
        return tuple(labels)

    hull = []
    for r, value in enumerate(minima):
        while len(hull) >= 2:
            a, h = hull[-2:]
            left = (r - h) * (minima[h] - minima[a])
            right = (h - a) * (value - minima[h])
            # Drop a collinear point. A small nonzero gap cannot safely
            # decide whether a change of slope is real.
            scale = (r - a) * max(1.0, abs(minima[a]), abs(minima[h]), abs(value))
            if left != right and abs(left - right) <= tolerance * scale:
                raise ValueError("unresolved log determinant hull")
            if left < right:
                break
            hull.pop()
        hull.append(r)

    order = []
    previous = set()
    for rank in hull[1:]:
        current = set(witnesses[rank])
        if not previous < current:
            raise ValueError("non-nested window witnesses")
        order.extend(labels[i] for i in sorted(current - previous))
        previous = current
    return tuple(order)
