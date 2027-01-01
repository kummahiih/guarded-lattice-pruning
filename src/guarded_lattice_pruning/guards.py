"""Select deletion orders using supplied, exact loss curves."""

from collections.abc import Sequence
from fractions import Fraction


def _validate_order(order, n, name):
    if any(type(label) is not int for label in order):
        raise TypeError(f"{name} must contain integer labels")
    if len(order) != n or set(order) != set(range(n)):
        raise ValueError(f"{name} must be a permutation of range({n})")


def _validate_losses(losses, n, name):
    if len(losses) != n + 1:
        raise ValueError(f"{name} must contain {n + 1} losses for ranks 0 through {n}")
    for rank, loss in enumerate(losses):
        if type(loss) not in (int, Fraction):
            raise TypeError(f"{name}[{rank}] must be an int or Fraction")
        if loss < 0:
            raise ValueError(f"{name}[{rank}] must be nonnegative")
    if losses[0] != 0:
        raise ValueError(f"{name} must start at zero")


def segment_guard(
    baseline: Sequence[int],
    candidate: Sequence[int],
    baseline_losses: Sequence[int | Fraction],
    candidate_losses: Sequence[int | Fraction],
) -> tuple[int, ...]:
    """Choose whole segments between equal sets of deleted labels (Algorithm 2).

    Both orders must permute range(n). Each curve gives the loss after 0
    through n deletions and must agree with the other curve at common masks.
    A candidate segment wins if it ties or improves every interior rank.
    """
    inputs = baseline, candidate, baseline_losses, candidate_losses
    if not all(isinstance(values, Sequence) for values in inputs):
        raise TypeError("orders and loss curves must be sequences")
    baseline, candidate, baseline_losses, candidate_losses = map(tuple, inputs)
    n = len(baseline)
    _validate_order(baseline, n, "baseline")
    _validate_order(candidate, n, "candidate")
    _validate_losses(baseline_losses, n, "baseline_losses")
    _validate_losses(candidate_losses, n, "candidate_losses")

    baseline_rank = {label: rank for rank, label in enumerate(baseline, 1)}
    furthest = 0
    start = 0
    result = []
    for rank, label in enumerate(candidate, 1):
        # Equal-size prefixes coincide exactly when every candidate label
        # so far lies within the first 'rank' positions of the baseline.
        furthest = max(furthest, baseline_rank[label])
        if furthest != rank:
            continue
        if baseline_losses[rank] != candidate_losses[rank]:
            raise ValueError(f"conflicting losses for the same mask at rank {rank}")

        safe = all(
            candidate_losses[r] <= baseline_losses[r]
            for r in range(start + 1, rank)
        )
        order = candidate if safe else baseline
        result.extend(order[start:rank])
        start = rank
    return tuple(result)
