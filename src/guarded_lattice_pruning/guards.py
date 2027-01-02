"""Select deletion orders using supplied, exact loss curves."""

from collections.abc import Sequence
from fractions import Fraction
from itertools import accumulate

from .geometry import validate_order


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


def _prefix_maxima(order, reference):
    """For each prefix of order, find the shortest reference prefix containing it."""
    positions = [0] * len(reference)
    for rank, label in enumerate(reference, 1):
        positions[label] = rank
    return tuple(accumulate((positions[label] for label in order), max, initial=0))


def _prepare_guard(baseline, candidate, baseline_losses, candidate_losses):
    inputs = baseline, candidate, baseline_losses, candidate_losses
    if not all(isinstance(values, Sequence) for values in inputs):
        raise TypeError("orders and loss curves must be sequences")
    baseline, candidate, baseline_losses, candidate_losses = map(tuple, inputs)
    n = len(baseline)
    validate_order(baseline, n, "baseline")
    validate_order(candidate, n, "candidate")
    _validate_losses(baseline_losses, n, "baseline_losses")
    _validate_losses(candidate_losses, n, "candidate_losses")

    candidate_in_baseline = _prefix_maxima(candidate, baseline)
    for rank, end in enumerate(candidate_in_baseline):
        # Containment at equal ranks means the two masks coincide.
        if end == rank and baseline_losses[rank] != candidate_losses[rank]:
            raise ValueError(f"conflicting losses for the same mask at rank {rank}")

    safe = tuple(c <= b for b, c in zip(baseline_losses, candidate_losses))
    return baseline, candidate, safe, candidate_in_baseline


def _guard_from_flags(baseline, candidate, safe, guard):
    """Scan decisions from a numerical policy without accepting rounded losses.

    A true flag permits the candidate mask at that rank. Common masks must
    always be permitted because they use the same loss as the baseline.
    """
    n = len(baseline)
    baseline = validate_order(baseline, n, "baseline")
    candidate = validate_order(candidate, n, "candidate")
    if not isinstance(safe, Sequence):
        raise TypeError("safe must be a sequence of booleans")
    safe = tuple(safe)
    if any(type(flag) is not bool for flag in safe):
        raise TypeError("safe must be a sequence of booleans")
    if len(safe) != n + 1:
        raise ValueError(f"safe must contain {n + 1} flags for ranks 0 through {n}")
    candidate_in_baseline = _prefix_maxima(candidate, baseline)
    for rank, end in enumerate(candidate_in_baseline):
        if end == rank and not safe[rank]:
            raise ValueError(f"cannot veto a common mask at rank {rank}")

    if guard == "segment":
        return _segment_scan(baseline, candidate, safe, candidate_in_baseline)
    if guard == "two_pass":
        return _two_pass_scan(baseline, candidate, safe, candidate_in_baseline)
    raise ValueError("guard must be 'two_pass' or 'segment'")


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
    inputs = _prepare_guard(baseline, candidate, baseline_losses, candidate_losses)
    return _segment_scan(*inputs)


def _segment_scan(baseline, candidate, safe, candidate_in_baseline):
    start = 0
    result = []
    for rank in range(1, len(baseline) + 1):
        if candidate_in_baseline[rank] != rank:
            continue
        order = candidate if all(safe[start + 1:rank]) else baseline
        result.extend(order[start:rank])
        start = rank
    return tuple(result)


def two_pass_guard(
    baseline: Sequence[int],
    candidate: Sequence[int],
    baseline_losses: Sequence[int | Fraction],
    candidate_losses: Sequence[int | Fraction],
) -> tuple[int, ...]:
    """Return a nested order attaining the best feasible loss at each rank.

    Use the same input contract as segment_guard. Prefer the candidate prefix
    on ties whenever it belongs to a complete path that never exceeds the
    baseline loss (Algorithm 5).
    """
    inputs = _prepare_guard(baseline, candidate, baseline_losses, candidate_losses)
    return _two_pass_scan(*inputs)


def _two_pass_scan(baseline, candidate, safe, candidate_in_baseline):
    baseline_in_candidate = _prefix_maxima(baseline, candidate)
    n = len(baseline)

    # Continue a reachable candidate path or switch from the baseline
    # when the new candidate prefix contains the previous baseline prefix.
    forward = [True] * (n + 1)
    for rank in range(1, n + 1):
        forward[rank] = safe[rank] and (
            forward[rank - 1] or baseline_in_candidate[rank - 1] <= rank
        )

    # Check that the path can also reach the full mask from this prefix.
    backward = [True] * (n + 1)
    for rank in range(n - 1, -1, -1):
        backward[rank] = safe[rank] and (
            backward[rank + 1] or candidate_in_baseline[rank] <= rank + 1
        )

    # The scans establish nesting, so consecutive sums differ by one label.
    result = []
    baseline_sum = candidate_sum = previous = 0
    for rank, (b, c) in enumerate(zip(baseline, candidate), 1):
        baseline_sum += b
        candidate_sum += c
        current = candidate_sum if forward[rank] and backward[rank] else baseline_sum
        result.append(current - previous)
        previous = current
    return tuple(result)
