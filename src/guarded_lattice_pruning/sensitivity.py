"""Exact grouped sensitivity scores and refitted loss curves."""

from collections.abc import Sequence
from fractions import Fraction

from .geometry import coordinates, validate_groups, validate_order
from .reconstruction import refit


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
    order = sorted(range(len(groups)), key=lambda label: (scores[label], label))
    return tuple(order), scores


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
