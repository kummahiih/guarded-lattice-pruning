"""Exact grouped sensitivity scores and refitted loss curves."""

from collections.abc import Sequence
from fractions import Fraction

from ._linalg import dot, exact_matrices, factor_spd, solve
from .geometry import coordinates, validate_groups, validate_order
from .reconstruction import refit


def _rank_scores(scores):
    order = sorted(range(len(scores)), key=lambda label: (scores[label], label))
    return tuple(order), scores


def static_order(
    W: Sequence[Sequence[int | Fraction]],
    H: Sequence[Sequence[int | Fraction]],
    groups: Sequence[Sequence[int]],
) -> tuple[tuple[int, ...], tuple[Fraction, ...]]:
    """Return the deletion order and scores indexed by original group label.

    Equal-width groups must partition the input coordinates. Score each group
    by deleting it alone and refitting the original layer. Lower labels win ties.
    """
    groups = validate_groups(groups, len(H))
    scores = tuple(refit(W, H, group)[2] for group in groups)
    return _rank_scores(scores)


def _group_score(W, lu, group):
    """Compute tr(W_J P_JJ^-1 W_J^T) using the raw precision P = H^-1."""
    block = []
    for j in group:
        column = solve(lu, (int(i == j) for i in range(len(lu))))
        # P is symmetric, so the selected entries also give row j of P_JJ.
        block.append(tuple(column[i] for i in group))

    block_lu = factor_spd(block, range(len(group)))
    score = Fraction(0)
    for row in W:
        weights = tuple(row[i] for i in group)
        score += dot(weights, solve(block_lu, weights))
    return score


def shared_static_order(
    W: Sequence[Sequence[int | Fraction]],
    H: Sequence[Sequence[int | Fraction]],
    groups: Sequence[Sequence[int]],
) -> tuple[tuple[int, ...], tuple[Fraction, ...]]:
    """Rank groups as in static_order, factoring the original moment once.

    Return the deletion order and scores indexed by original group label.
    Solve for one column at a time and keep only the current precision block.
    Beyond the moment factor and validated inputs, this takes O(d + b^2)
    storage for d coordinates and group width b.
    """
    W, H = exact_matrices(W, H)
    groups = validate_groups(groups, len(H))
    lu = factor_spd(H, range(len(H)))
    if len(groups) == 1:
        # For complete deletion P_JJ^-1 is H itself in original coordinates.
        loss = sum(w * dot(h, row) for row in W for w, h in zip(row, H))
        return (0,), (loss,)
    scores = tuple(_group_score(W, lu, group) for group in groups)
    return _rank_scores(scores)


def greedy_order(
    W: Sequence[Sequence[int | Fraction]],
    H: Sequence[Sequence[int | Fraction]],
    groups: Sequence[Sequence[int]],
) -> tuple[tuple[int, ...], tuple[Fraction, ...]]:
    """Return the greedy deletion order and total losses from rank zero onward.

    Refit the original layer for every one-group extension of the current
    mask, breaking equal losses by original group label. For n groups this
    takes n * (n + 1) / 2 direct refits, including the final deletion.
    """
    groups = validate_groups(groups, len(H))
    remaining = dict(enumerate(groups))
    deleted: tuple[int, ...] = ()
    order = []
    losses = [Fraction(0)]
    while remaining:
        loss, winner = min(
            (refit(W, H, deleted + group)[2], label)
            for label, group in remaining.items()
        )
        deleted += remaining.pop(winner)
        order.append(winner)
        losses.append(loss)
    return tuple(order), tuple(losses)


def loss_curve(
    W: Sequence[Sequence[int | Fraction]],
    H: Sequence[Sequence[int | Fraction]],
    groups: Sequence[Sequence[int]],
    order: Sequence[int],
) -> tuple[Fraction, ...]:
    """Refit the original layer at every prefix of a group permutation.

    Rank zero deletes nothing. Each following rank deletes one more whole
    group, through complete deletion at rank len(groups).
    """
    groups = validate_groups(groups, len(H))
    order = validate_order(order, len(groups))
    deleted = coordinates(groups, order)
    width = len(groups[0])
    return tuple(
        refit(W, H, deleted[:end])[2]
        for end in range(0, len(deleted) + 1, width)
    )


def _eliminate_last(residual, k):
    """Check pivot k and replace the leading k-by-k block by its Schur complement."""
    pivot_row = residual[k]
    pivot = pivot_row[k]
    if pivot <= 0:
        raise ValueError("H must be positive definite")
    for i in range(k):
        row = residual[i]
        scale = row[k] / pivot
        for j in range(i + 1):
            row[j] -= scale * pivot_row[j]
            residual[j][i] = row[j]


def sweep_losses(
    W: Sequence[Sequence[int | Fraction]],
    H: Sequence[Sequence[int | Fraction]],
    groups: Sequence[Sequence[int]],
    order: Sequence[int],
) -> tuple[Fraction, ...]:
    """Score every deletion prefix in one reverse elimination (Algorithm 3).

    As in loss_curve, groups have equal width and H must be symmetric
    positive definite. No fitted coefficients are constructed.

    For m outputs and d inputs, the weight Gram takes O(m d^2) operations.
    Elimination takes O(d^3). With group width b, scoring rank r visits
    (b r)^2 entries, at most O(d^3) across all ranks. Including validated
    copies, storage is O(d^2 + m d) scalars. Counts ignore rational bit growth.
    """
    W, H = exact_matrices(W, H)
    groups = validate_groups(groups, len(H))
    order = validate_order(order, len(groups))
    perm = coordinates(groups, order)
    width = len(groups[0])

    columns = tuple(zip(*W))
    gram = [[dot(columns[i], columns[j]) for j in perm] for i in perm]
    residual = [[H[i][j] for j in perm] for i in perm]
    losses = [Fraction(0)] * (len(groups) + 1)
    for end in range(len(H), 0, -1):
        # The leading block is conditioned on the retained suffix perm[end:].
        if end % width == 0:
            losses[end // width] = sum(
                residual[i][j] * gram[i][j]
                for i in range(end)
                for j in range(end)
            )
        _eliminate_last(residual, end - 1)
    return tuple(losses)
