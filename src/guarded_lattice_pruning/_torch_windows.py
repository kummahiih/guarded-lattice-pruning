"""Batched principal minors of forward-conditioned static windows."""

from collections.abc import Mapping
import math
from types import MappingProxyType
from typing import NamedTuple

import torch

from . import torch_backend as backend
from ._window_hull import local_masks, refine_window
from .geometry import coordinates
from .gpu_memory import MemoryPlan


class WindowAudit(NamedTuple):
    """Local proposal diagnostics. Subset counts include each empty set."""

    window_size: int
    fallbacks: Mapping[int, str]
    subsets: int
    max_batch: int
    plan: MemoryPlan | None
    rcond: float | None
    log_tolerance: float | None


def _templates(size, device):
    # Stage one flattened table per distinct size, independent of the number
    # of windows or tiles. No tensor of global subsets is constructed.
    ranks = local_masks(size)
    flat = backend._indices(tuple(i for rank in ranks for mask in rank for i in mask), device)
    lengths = [r * len(rank) for r, rank in enumerate(ranks, 1)]
    return tuple(part.view(-1, r) for r, part in enumerate(flat.split(lengths), 1))


def _rank_costs(blocks, scales, masks, width, limit, tolerance):
    """All windows in this tile use the same local cardinality and group width."""
    count = len(masks)
    values = blocks.new_empty((len(blocks) * count,))
    offsets = torch.arange(width, device=blocks.device)
    for start in range(0, len(values), limit):
        stop = min(start + limit, len(values))
        batch = torch.arange(start, stop, device=blocks.device)
        window = batch // count
        labels = masks.index_select(0, batch % count)
        ids = (labels[:, :, None] * width + offsets).flatten(1)
        minors = blocks[window[:, None, None], ids[:, :, None], ids[:, None, :]]
        lower, failed = backend._checked_blocks(minors, tolerance)
        # log det(D H D) = 2 sum(log(diag(L))) + sum(log(||W_i||²)).
        cost = lower.diagonal(dim1=1, dim2=2).log().sum(dim=1).mul_(2)
        cost.add_(scales[window[:, None], ids].sum(dim=1))
        values[start:stop].copy_(cost.masked_fill_(failed, math.nan))
        del minors, lower
    return values.view(len(blocks), count)


def _summarize(costs, zero, out):
    """Keep the first original-ID minimum and nearest strictly larger cost."""
    invalid = ~torch.isfinite(costs).all(dim=1)
    low, winner = costs.min(dim=1)
    costs.masked_fill_(costs == low[:, None], math.inf)
    out[:, 0].copy_(low)
    out[:, 1].copy_(winner)
    out[:, 2].copy_(costs.amin(dim=1))
    out[:, 3].copy_(invalid.to(costs.dtype).mul_(2).masked_fill_(zero, 1))


def _window_tile(factor, log_norms, rows, first, templates, plan, tolerance, out):
    # In forward static order, L_CC L_CC.T is the Schur complement after
    # eliminating every preceding window. Sort rows by original label only
    # *after* factoring. The columns of the local factor stay in static order.
    size = len(templates)
    side = size * plan.group_width
    rows = rows.view(-1, side)
    cols = torch.arange(first, first + rows.numel(), device=factor.device).view(-1, side)
    local = factor[rows[:, :, None], cols[:, None, :]]
    blocks = torch.bmm(local, local.transpose(1, 2))
    del local
    scales = log_norms[rows]
    zero = torch.isneginf(scales).any(dim=1)
    for r, masks in enumerate(templates):
        costs = _rank_costs(blocks, scales, masks, plan.group_width, plan.rhs_width, tolerance)
        _summarize(costs, zero, out[r::size])
        del costs


def _column_logs(W, chunk_rows):
    """Compute log squared norms without squaring extreme original weights."""
    peaks = torch.linalg.vector_norm(W, ord=math.inf, dim=0)
    peaks.masked_fill_(peaks == 0, 1.0)
    sums = W.new_zeros((W.size(1),))
    for start in range(0, len(W), chunk_rows):
        sums.add_((W[start:start + chunk_rows] / peaks).square_().sum(dim=0))
    # A true zero column has log scale -inf and disables just its window.
    return sums.log_().add_(peaks.log_(), alpha=2)


def _summaries(factor, log_norms, rows, size, plan, tolerance):
    """Keep the full factor on its device and return only four numbers per rank."""
    width = plan.group_width
    n = plan.inputs // width
    report = factor.new_empty((n, 4))
    full, tail = divmod(n, size)
    for offset, count, q in ((0, full, size), (full * size, int(tail > 0), tail)):
        if not count:
            continue
        templates = _templates(q, factor.device)
        for start in range(0, count, plan.rhs_width):
            lo = offset + start * q
            hi = offset + min(start + plan.rhs_width, count) * q
            _window_tile(
                factor, log_norms, rows[lo * width:hi * width], lo * width,
                templates, plan, tolerance, report[lo:hi],
            )
        del templates
    return backend._read(report)


def window_proposal(W, H, groups, static, size, policy):
    """Propose disjoint refinements from the same effective moment as scoring."""
    width, n = len(groups[0]), len(groups)
    d = len(H)
    q = min(size, n)
    # A size-q template contains q * 2**(q-1) group IDs. Reserve its
    # device copy along with probe vectors and small reduction scratch.
    entries = q * (1 << (q - 1))
    if W.device.type == "cuda":
        memory = policy.memory
        policy = policy._replace(memory=memory._replace(
            host_workspace_bytes=memory.host_workspace_bytes + 8 * entries,
        ))
    plan = backend._plan(
        "windows", d, len(W), policy, W.device, resident_inputs=("moment", "weights"),
        group_width=width, window_size=size, rhs_width=policy.window_batch,
        state=8 * (8 * d + 32 + entries),
    )
    indices = backend._indices(coordinates(groups, static), W.device)
    matrix = H.index_select(0, indices).index_select(1, indices)
    tolerance = 64 * d * torch.finfo(W.dtype).eps
    factor, _, rcond = backend._checked_factor(matrix, tolerance)
    del matrix
    # Within each window, gather whole groups by original ID. Every subset
    # template now has the same lexicographic meaning across the batch.
    starts = range(0, n, size)
    positions = tuple(
        i for start in starts
        for i in sorted(range(start, min(start + size, n)), key=static.__getitem__)
    )
    rows = backend._indices(
        tuple(i * width + j for i in positions for j in range(width)), W.device,
    )
    # The normalized weight tile fits in the released gathered moment space.
    logs = _column_logs(W, min(policy.chunk_rows, d)).index_select(0, indices)
    summary = _summaries(factor, logs, rows, size, plan, tolerance)
    del factor

    bound = tolerance * q * width / rcond
    order, fallbacks = [], {}
    subsets = 0
    for number, start in enumerate(starts):
        window = static[start:start + size]
        subsets += 1 << len(window)
        try:
            order.extend(refine_window(window, summary[start:start + size], bound))
        except ValueError as error:
            fallbacks[number] = str(error)
            order.extend(window)
    # At the middle rank of the full windows, the largest tile is saturated.
    audit = WindowAudit(size, MappingProxyType(fallbacks), subsets, plan.rhs_width,
                        plan, rcond, bound)
    return tuple(order), audit
