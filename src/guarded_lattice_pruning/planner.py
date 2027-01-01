"""Compose exact single-layer proposals, loss curves, guards and refits."""

from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from types import MappingProxyType
from typing import NamedTuple

from ._linalg import exact_matrices
from .filtration import FlagUnavailable, exact_flag
from .geometry import coordinates, validate_groups, validate_order
from .guards import _prefix_maxima, segment_guard, two_pass_guard
from .reconstruction import refit
from .sensitivity import shared_static_order, sweep_losses


_Fit = tuple[tuple[int, ...], tuple[tuple[Fraction, ...], ...], Fraction]


class Plan(NamedTuple):
    """The selected group order and its losses, alongside the scored alternatives.

    Each fits[r] holds the retained column IDs, compact rows and loss after
    deleting order[:r]. Without a candidate, both candidate fields are None
    and exposed_masks is empty. An explicit static run has no fallback reason.
    """

    static_order: tuple[int, ...]
    candidate_order: tuple[int, ...] | None
    exposed_masks: tuple[tuple[int, ...], ...]
    static_losses: tuple[Fraction, ...]
    candidate_losses: tuple[Fraction, ...] | None
    order: tuple[int, ...]
    losses: tuple[Fraction, ...]
    fallback_reason: str | None
    fits: Mapping[int, _Fit]


def _requested_budgets(budgets, n):
    if isinstance(budgets, (str, bytes, bytearray, Mapping)):
        raise TypeError("budgets must contain deletion counts")
    requested = set()
    for budget in budgets:
        if type(budget) is not int:
            raise TypeError("budgets must be integers")
        if not 0 <= budget <= n:
            raise ValueError(f"budgets must be between 0 and {n}")
        requested.add(budget)
    return sorted(requested)


def plan(
    W: Sequence[Sequence[int | Fraction]],
    H: Sequence[Sequence[int | Fraction]],
    groups: Sequence[Sequence[int]],
    budgets: Iterable[int],
    *,
    candidate: str | Sequence[int] | None = "exact",
    guard: str = "two_pass",
) -> Plan:
    """Guard all ranks and return fits for the requested counts of deleted groups.

    Supply integers or Fractions and a positive definite calibration moment H.
    The exact loss comparison applies only to this layer on that moment.
    The default candidate="exact" needs at most eight groups and nonzero
    weight columns. Otherwise the plan records a fallback reason and uses
    the static order. Pass candidate=None for static refitting alone.

    A permutation of group IDs supplies a challenger at any group count.
    The planner snapshots the order and scores it on W and H without flag
    enumeration, exposed masks or fallback. Set guard="segment" to compare
    whole segments between common masks.

    Static scores share one moment factorization. Each distinct order needs
    one sweep, and only distinct requested budgets need coefficient refits.
    The exact flag separately factors every nonempty subset of groups.

    >>> from guarded_lattice_pruning import plan
    >>> H = ((4, 0, 5), (0, 3, 0), (5, 0, 9))
    >>> result = plan(((1, 1, 1),), H, ((0,), (1,), (2,)), budgets=[2])
    >>> result.order
    (0, 1, 2)
    >>> result.fits[2]
    ((2,), ((Fraction(14, 9),),), Fraction(38, 9))
    """
    use_flag = isinstance(candidate, str)
    if use_flag and candidate != "exact":
        raise ValueError("candidate must be 'exact', a group permutation or None")
    if guard not in ("two_pass", "segment"):
        raise ValueError("guard must be 'two_pass' or 'segment'")

    W, H = exact_matrices(W, H)
    groups = validate_groups(groups, len(H))
    proposal = None
    if candidate is not None and not use_flag:
        proposal = validate_order(candidate, len(groups), "candidate")
    requested = _requested_budgets(budgets, len(groups))

    baseline, _ = shared_static_order(W, H, groups)
    exposed = ()
    fallback_reason = None
    if use_flag:
        try:
            proposal, exposed, _ = exact_flag(W, H, groups)
        except FlagUnavailable as error:
            fallback_reason = str(error)

    static_losses = sweep_losses(W, H, groups, baseline)
    candidate_losses = None
    order, losses = baseline, static_losses
    if proposal == baseline:
        candidate_losses = static_losses
    elif proposal is not None:
        candidate_losses = sweep_losses(W, H, groups, proposal)
        select = two_pass_guard if guard == "two_pass" else segment_guard
        order = select(baseline, proposal, static_losses, candidate_losses)
        # Containment at equal ranks identifies the static mask, even after
        # a different deletion sequence. Both guards check shared masks agree.
        losses = tuple(
            static_losses[r] if end == r else candidate_losses[r]
            for r, end in enumerate(_prefix_maxima(order, baseline))
        )

    fits = {
        r: refit(W, H, coordinates(groups, order[:r]))
        for r in requested
    }
    return Plan(
        baseline, proposal, exposed, static_losses, candidate_losses,
        order, losses, fallback_reason, MappingProxyType(fits),
    )
