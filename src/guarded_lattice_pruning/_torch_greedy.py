"""Recomputed group scores using a shrinking FP64 precision and fit."""

import math
from collections.abc import Mapping
from typing import NamedTuple

import torch

from . import torch_backend as backend
from ._greedy_path import greedy_path
from .geometry import coordinates, validate_groups
from .gpu_memory import MemoryPlan, _check_integer


class GreedyAudit(NamedTuple):
    """Rebase keys and uncertain ranks identify one-based deletion decisions."""

    device: torch.device
    dtype: torch.dtype
    plan: MemoryPlan
    curve: backend.CurveAudit
    decisions: int
    evaluations: int
    rebases: Mapping[int, str]
    uncertain_ranks: tuple[int, ...]
    relative_tolerance: float
    max_relative_drift: float


class GreedyResult(NamedTuple):
    order: tuple[int, ...]
    losses: tuple[float, ...]
    audit: GreedyAudit


class _State(NamedTuple):
    precision: torch.Tensor
    fitted: torch.Tensor
    failed: torch.Tensor
    relative: float


def _bad_solve(matrix, solution, rhs, tolerance):
    """Check each column of AX = B before discarding B."""
    # A large, accurate output must not mask a failed smaller solve.
    scale = torch.linalg.vector_norm(solution, ord=math.inf, dim=0)
    scale.mul_(torch.linalg.matrix_norm(matrix, ord=math.inf))
    scale.add_(torch.linalg.vector_norm(rhs, ord=math.inf, dim=0))
    error = rhs.addmm_(matrix, solution, alpha=-1).abs_().amax(dim=0)
    return (~torch.isfinite(scale) | ~torch.isfinite(error) | (error > tolerance * scale)).any()


def _symmetric(matrix):
    # Halve before adding to avoid overflow in the diagonal entries.
    matrix.mul_(0.5)
    return matrix + matrix.T


def _refresh(W, H, groups, labels, tolerance):
    """Recover K = H[T,T]^-1 and V = W H[:,T] K in live label order."""
    ids = backend._indices(coordinates(groups, labels), W.device)
    moment = H[ids[:, None], ids[None, :]]
    factor, _, rcond = backend._checked_factor(moment, tolerance)
    eye = torch.eye(len(ids), device=W.device, dtype=W.dtype)
    precision = _symmetric(backend._solve(factor, eye))
    failed = _bad_solve(moment, precision, eye, tolerance)
    del eye
    if len(labels) == len(groups):
        fitted = W.index_select(1, ids)
    else:
        rhs = (W @ H.index_select(1, ids)).T
        failed.logical_or_(~backend._finite(rhs))
        rhs.masked_fill_(failed, 0.0)
        fitted = backend._solve(factor, rhs).T
        failed.logical_or_(_bad_solve(moment, fitted.T, rhs, tolerance))
    relative = 64 * max(W.shape) * torch.finfo(W.dtype).eps / rcond
    return _State(precision, fitted, failed, relative)


def _scores(state, plan, tolerance):
    """One compact transfer for all remaining alternatives, even across tiles."""
    K, V, failed, relative = state
    b = plan.group_width
    n = len(K) // b
    tile = plan.rhs_width // b
    diagonal = K.view(n, b, n, b).diagonal(dim1=0, dim2=2).movedim(2, 0)
    columns = V.view(len(V), n, b).transpose(0, 1)
    values = V.new_empty((n,))
    for start in range(0, n, tile):
        part = slice(start, start + tile)
        # Both inputs are scratch in the checked joint solve, even for one group.
        blocks = diagonal[part].clone(memory_format=torch.contiguous_format)
        weights = columns[part].clone(memory_format=torch.contiguous_format).transpose(1, 2)
        weights.masked_fill_(failed, 0.0)
        values[part].copy_(backend._joint_scores(blocks, weights, tolerance))
        del blocks, weights
    return backend._read(values.masked_fill_(failed, math.nan)), relative


def _remove(state, index, width, tolerance):
    """Remove J and update the surviving coordinates T using a shared solve."""
    K, V, _, relative = state
    j = slice(index * width, (index + 1) * width)
    ids = torch.arange(len(K), device=K.device)
    keep = torch.cat((ids[:j.start], ids[j.stop:]))
    pivot = K[j, j].clone()
    lower, failed = backend._checked_blocks(pivot[None], tolerance)
    cross = K[j].index_select(1, keep)
    # X = K_JJ^-1 K_JT. Carry the status to the next decision boundary.
    solution = backend._solve(lower[0], cross)
    bad = failed[0] | _bad_solve(pivot, solution, cross.clone(), tolerance)
    precision = K[keep[:, None], keep[None, :]]
    precision.addmm_(cross.T, solution, alpha=-1)
    precision = _symmetric(precision)
    fitted = V.index_select(1, keep)
    fitted.addmm_(V[:, j], solution, alpha=-1)
    bad.logical_or_(~backend._finite(precision) | ~backend._finite(fitted))
    return _State(precision, fitted, bad, relative)


def generate(W, H, groups, policy, max_steps, rebase_interval):
    device = backend._target(policy)
    outputs, d = backend._layer_shape(W, H, device, policy.dtype)
    groups = validate_groups(groups, d)
    n, width = len(groups), len(groups[0])
    _check_integer("max_steps", max_steps, 1)
    _check_integer("rebase_interval", rebase_interval, 1)
    if n > max_steps:
        raise ValueError(f"greedy needs {n} decisions, exceeding max_steps={max_steps}")

    # Keep compact host labels, estimates and diagnostics across both stages.
    memory = policy.memory
    memory = memory._replace(host_workspace_bytes=memory.host_workspace_bytes + 8 * (8 * n + 1))
    policy = policy._replace(memory=memory)
    plan = backend._plan(
        "greedy", d, outputs, policy, device, resident_inputs=("moment", "weights"),
        group_width=width, rhs_width=policy.rhs_width, state=8 * (8 * d + 32),
    )
    tolerance = 64 * d * torch.finfo(W.dtype).eps
    with torch.autocast(device.type, enabled=False):
        backend._check_layer(W, H)
        path = greedy_path(
            n, rebase_interval,
            refresh=lambda labels: _refresh(W, H, groups, labels, tolerance),
            remove=lambda state, index: _remove(state, index, width, tolerance),
            score=lambda state: _scores(state, plan, tolerance),
        )
    # The dense state dies with greedy_path. Only a fresh sweep of the
    # original layer supplies losses, regardless of the accumulated estimates.
    curve = backend.sweep_losses(W, H, groups, path.order, policy=policy)
    audit = GreedyAudit(device, W.dtype, plan, curve.audit, n, path.evaluations, path.rebases,
                        path.uncertain_ranks, path.relative_tolerance, path.drift(curve.losses))
    return GreedyResult(path.order, curve.losses, audit)
