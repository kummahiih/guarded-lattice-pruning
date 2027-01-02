"""Plan FP64 scoring and curve buffers before allocating any factors."""

from .geometry import validate_order
from .planner import _requested_budgets


def score_tiles(groups):
    """Yield whole groups in tiles of up to 64 columns, or one wider group.

    A single group costs the full energy directly. For multiple groups,
    never solve for all identity columns at once.
    """
    if len(groups) > 1:
        tile = min(len(groups) - 1, max(1, 64 // len(groups[0])))
        for start in range(0, len(groups), tile):
            yield groups[start:start + tile]


def check_workspace(shape, groups, cap, *, distinct=1, budgets=()):
    """Bound FP64 array payloads before creating any factors or output fits."""
    if type(cap) is not int:
        raise TypeError("max_workspace_bytes must be an integer")
    if cap < 0:
        raise ValueError("max_workspace_bytes must be nonnegative")
    m, d = shape
    b = len(groups[0])
    # Allow for FP64 inputs, permutations, metric, factor, solve and audit
    # temporaries. Only one order's working set is live at a time.
    working = 8 * d * d + 10 * m * d + 16 * (m + d)
    # Include retained IDs and compact weights for every distinct result.
    saved = 2 * len(groups) + 1 + sum((m + 1) * (d - b * r) for r in budgets)
    required = 8 * (working + distinct * saved)
    if required > cap:
        raise MemoryError(f"FP64 workspace needs {required} bytes, cap is {cap}")
    return required


def plan_sweeps(shape, groups, orders, budgets, cap):
    """Freeze requests and charge shared results once, including all fits."""
    orders = tuple(validate_order(order, len(groups)) for order in orders)
    if not orders:
        raise ValueError("at least one deletion order is required")
    requested = tuple(_requested_budgets(budgets, len(groups)))
    size = check_workspace(
        shape, groups, cap, distinct=len(set(orders)), budgets=requested,
    )
    return orders, requested, size
