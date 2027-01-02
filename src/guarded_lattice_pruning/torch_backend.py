"""Optional FP64 tensor backend with audited FP32 planning.

This example uses a stream of CPU matrices and a 1 GiB host limit.

    policy = TorchPolicy("cpu", MemoryPolicy(free_gpu_bytes=0, host_cap_bytes=1 << 30))
    result = calibration_moment(batches, policy=policy)
    ranking = shared_static_order(W, result.raw, groups, policy=policy)
    curve = sweep_losses(W, result.raw, groups, ranking.order, policy=policy)
    fit = refit(W, result.raw, deleted, policy=policy, damping=result.damping)

For a possibly singular stream, pass a positive shift explicitly.

    moment = calibration_moment(batches, policy=policy, damping=eta)
    result = plan(W, moment.raw, groups, budgets, policy=policy,
                  allow_psd=True, damping=moment.damping)
"""

from collections.abc import Iterable
import math
import re
from typing import NamedTuple

import torch

from ._numerical_guard import NumericalPolicy, _nonnegative
from ._score_order import rank_scores
from ._stage_timer import stage
from .geometry import coordinates, validate_groups, validate_order
from .gpu_memory import (
    MemoryPlan, MemoryPolicy, _check_integer, _check_policy, estimate_workspace,
)
from .reconstruction import _partition


class TorchPolicy(NamedTuple):
    """Use CPU or a specific CUDA device, e.g. "cuda:0".

    stage_from_cpu allows staging calibration batches for CUDA. Refit and
    score inputs must be on the target and are counted automatically. Include
    caller-owned batches and other resident storage in host_workspace_bytes
    or other_model_bytes. Reserve backend scratch in the memory policy.
    CPU execution uses the host cap and needs no GPU.
    window_batch caps the number of local matrices in a factorization batch.
    For plan only, dtype=torch.float32 requests FP32 scores and loss sweeps
    with an FP64 reference. The opt-in PSD path requires FP64 throughout
    planning and supports explicit FP32 storage casts.
    """

    device: str
    memory: MemoryPolicy
    dtype: torch.dtype = torch.float64
    chunk_rows: int = 256
    stage_from_cpu: bool = False
    rhs_width: int = 256
    window_batch: int = 256


class MomentAudit(NamedTuple):
    valid_rows: int
    device: torch.device
    dtype: torch.dtype
    plan: MemoryPlan
    converted_rows: int
    transfer_bytes: int


class Moment(NamedTuple):
    raw: torch.Tensor
    damping: float
    audit: MomentAudit


def _target(policy, *, planning=False):
    if not isinstance(policy, TorchPolicy):
        raise TypeError("policy must be a TorchPolicy")
    _check_policy(policy.memory)
    _check_integer("chunk_rows", policy.chunk_rows, 1)
    _check_integer("rhs_width", policy.rhs_width, 1)
    _check_integer("window_batch", policy.window_batch, 1)
    if policy.dtype != torch.float64 and not (planning and policy.dtype == torch.float32):
        raise ValueError("only plan supports FP32 work, otherwise use FP64")
    if type(policy.stage_from_cpu) is not bool:
        raise TypeError("stage_from_cpu must be a boolean")
    if policy.device == "cpu":
        if policy.stage_from_cpu:
            raise ValueError("CPU staging requires a CUDA target")
    else:
        name = policy.device
        if not isinstance(name, str) or not re.fullmatch(r"cuda:(0|[1-9][0-9]*)", name):
            raise ValueError("device must be 'cpu' or a named CUDA device such as 'cuda:0'")
        if int(name[5:]) >= torch.cuda.device_count():
            raise RuntimeError(f"requested device {name} is unavailable")
    return torch.device(policy.device)


def _damping(value, *, allow_psd=False):
    if type(allow_psd) is not bool:
        raise TypeError("allow_psd must be a boolean")
    _nonnegative(value, "damping")
    if allow_psd and not value:
        raise ValueError("allow_psd requires strictly positive damping")
    return float(value)


def _reserve(policy, device, *, resident=0, host=0):
    """Charge tensors retained across calls to the individual stage planners."""
    memory = policy.memory
    if device.type == "cpu":
        host += resident
    else:
        memory = memory._replace(other_model_bytes=memory.other_model_bytes + resident)
    memory = memory._replace(host_workspace_bytes=memory.host_workspace_bytes + host)
    return policy._replace(memory=memory)


def _plan(stage, width, outputs, policy, device, *, state, bias_bytes=0, **options):
    memory = policy.memory
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        memory = memory._replace(
            free_gpu_bytes=min(free, memory.free_gpu_bytes),
            allocator_bytes=memory.allocator_bytes + state,
            other_model_bytes=memory.other_model_bytes + bias_bytes,
        )
    else:
        memory = memory._replace(
            host_workspace_bytes=memory.host_workspace_bytes + state + bias_bytes,
        )
    plan = estimate_workspace(
        stage, width, outputs, policy=memory, device=device.type, **options,
    )
    if not plan.accepted:
        raise MemoryError(", ".join(plan.reasons))
    return plan


def _batch(batch, source):
    rows, mask = batch if isinstance(batch, tuple) else (batch, None)
    if not isinstance(rows, torch.Tensor) or rows.layout != torch.strided:
        raise TypeError("expected a dense activation tensor")
    if rows.ndim != 2 or not rows.size(1):
        raise ValueError("activations must be a matrix with positive width")
    if rows.dtype not in (torch.float32, torch.float64):
        raise ValueError("activation storage must be FP32 or FP64")
    if rows.device != source:
        raise ValueError(f"expected activations on {source}")
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.layout != torch.strided:
            raise TypeError("expected a dense validity mask")
        if mask.dtype != torch.bool or mask.shape != (len(rows),):
            raise ValueError("expected one boolean per activation row")
        if mask.device != source:
            raise ValueError(f"expected mask on {source}")
    return rows, mask


def _finite(tensor):
    # Avoid a square mask or a contiguous copy of a strided input.
    if tensor.is_contiguous():
        low, high = torch.aminmax(tensor)
    else:
        low, high = tensor.amin(), tensor.amax()
    return torch.isfinite(low) & torch.isfinite(high)


def _read(tensor):
    """Read a scalar check or compact summary at a stage boundary."""
    with stage("transfers"):
        return tensor.item() if tensor.ndim == 0 else tensor.tolist()


def _indices(ids, device):
    with stage("transfers"):
        return torch.tensor(ids, device=device, dtype=torch.int64)


@torch.inference_mode()
def calibration_moment(
    batches: Iterable[torch.Tensor | tuple[torch.Tensor, torch.Tensor]],
    *,
    policy: TorchPolicy,
    damping: float = 0.0,
) -> Moment:
    """Stream matrices of post-activation rows or (matrix, valid mask) pairs.

    Each dense matrix has shape (rows, width), with one optional boolean
    per row. True means valid. Accumulate in FP64, widening FP32 inputs
    by tile. With stage_from_cpu, transfer FP64 tiles and optional boolean
    masks from the host. The audit counts conversions and input transfers
    including padding. The returned mean is always raw. Damping is recorded
    for a later refit only.
    """
    device = _target(policy)
    source = torch.device("cpu") if policy.stage_from_cpu else device
    damping = _damping(damping)

    converted = transferred = 0
    plan = None
    with torch.autocast(device.type, enabled=False):
        for batch in batches:
            rows, mask = _batch(batch, source)
            width = rows.size(1)
            if plan is None:
                # Reserve the counter, extrema, finite checks and final status.
                plan = _plan("moment", width, 1, policy, device, state=64,
                             chunk_rows=policy.chunk_rows)
                raw = torch.zeros((width, width), device=device, dtype=policy.dtype)
                count = torch.zeros((), device=device, dtype=torch.int64)
                finite = torch.ones((), device=device, dtype=torch.bool)
                buffer = raw.new_empty((plan.chunk_rows, width))
                padding = torch.empty(plan.chunk_rows, device=device, dtype=torch.bool)
            elif width != plan.inputs:
                raise ValueError("inconsistent activation width")

            if rows.dtype != policy.dtype:
                converted += len(rows)
            if policy.stage_from_cpu:
                transferred += rows.numel() * raw.element_size()
                if mask is not None:
                    transferred += mask.numel() * mask.element_size()

            for start in range(0, len(rows), plan.chunk_rows):
                stop = min(start + plan.chunk_rows, len(rows))
                tile = buffer[:stop - start]
                if policy.stage_from_cpu:
                    # Widen and pack strided inputs in one host tile.
                    tile.copy_(rows[start:stop].to(
                        dtype=policy.dtype, memory_format=torch.contiguous_format,
                    ))
                else:
                    tile.copy_(rows[start:stop])
                if mask is None:
                    count.add_(len(tile))
                else:
                    valid = padding[:len(tile)].copy_(mask[start:stop])
                    count.add_(valid.sum())
                    # Zero padding before arithmetic, even if it contains NaN.
                    # A fixed-size tile avoids a CUDA nonzero synchronization.
                    tile.masked_fill_(valid.logical_not_()[:, None], 0.0)
                finite.logical_and_(_finite(tile))
                # Keep invalid values out of the product without reading a
                # device flag here. Reject the entire result at the boundary.
                tile.masked_fill_(~finite, 0.0)
                raw.addmm_(tile.T, tile)
            del rows, mask, batch

        if plan is None:
            raise ValueError("at least one valid row is required")
        # Transfer only the count and status at the end of the stream.
        finite.logical_and_(_finite(raw))
        valid_rows, ok = torch.stack((count, finite.long())).tolist()
        if not valid_rows:
            raise ValueError("at least one valid row is required")
        if not ok:
            raise ValueError("nonfinite valid activation or moment overflow")
        raw.div_(valid_rows)
        audit = MomentAudit(valid_rows, raw.device, raw.dtype, plan, converted, transferred)
        return Moment(raw, damping, audit)


class PSDAudit(NamedTuple):
    """Numerical screen of H₀ before damping. Scale is max |H₀[i,j]|.

    Require nonnegative variances and a minimum eigenvalue of H₀ / scale
    at least -64 * width * FP64 epsilon. Use zero for the minimum of an
    all-zero moment. This roundoff allowance is independent of damping.
    """

    raw_scale: float
    relative_min_eigenvalue: float
    relative_tolerance: float
    damping: float


class RefitAudit(NamedTuple):
    """Worst pivot and reciprocal condition estimate across checked moments."""

    device: torch.device
    dtype: torch.dtype
    plan: MemoryPlan
    symmetry_error: float
    relative_pivot: float
    rcond: float
    scaled_residual: float
    tolerance: float
    factorizations: int = 1
    psd: PSDAudit | None = None


class Refit(NamedTuple):
    retained: tuple[int, ...]
    weights: torch.Tensor
    bias: torch.Tensor | None
    raw_loss: float
    optimized_loss: float
    damping: float
    audit: RefitAudit


def _solve(factor, rhs):
    intermediate = torch.linalg.solve_triangular(factor, rhs, upper=False)
    return torch.linalg.solve_triangular(factor.T, intermediate, upper=True)


def _rcond(matrix, factor):
    """Estimate 1 / cond_1 using a Hager step and an alternating probe.

    Symmetry lets the transpose solve reuse the same factor. The probes
    use O(d) vector storage and can underestimate the condition number.
    """
    d = len(matrix)
    probe = matrix.new_full((d, 1), 1.0 / d)
    y = _solve(factor, probe)
    norm = y.abs().sum()
    signs = y.sign().masked_fill_(y == 0, 1.0)
    largest = _solve(factor, signs).abs().argmax()
    probe.zero_().scatter_(0, largest.reshape(1, 1), 1.0)
    norm = torch.maximum(norm, _solve(factor, probe).abs().sum())
    probe = torch.linspace(1, 2, d, device=matrix.device, dtype=matrix.dtype)
    probe[1::2].neg_()
    probe.div_(probe.abs().sum())
    norm = torch.maximum(norm, _solve(factor, probe[:, None]).abs().sum())
    return norm.reciprocal() / torch.linalg.matrix_norm(matrix, ord=1)


def _checked_factor(matrix, tolerance):
    factor, info = torch.linalg.cholesky_ex(matrix, check_errors=False)
    if _read(info) != 0:
        raise ValueError("the full moment must be positive definite")
    # Compare squared Cholesky pivots to the largest diagonal in raw units.
    pivot = factor.diagonal().amin().square() / matrix.diagonal().amax()
    # Cholesky commonly returns column-major storage. Reduce over its
    # contiguous orientation to avoid materializing another square copy.
    finite = _finite(factor if factor.is_contiguous() else factor.T)
    if not _read(finite & torch.isfinite(pivot) & (pivot > tolerance)):
        raise ValueError("unreliable Cholesky pivot")
    rcond = _rcond(matrix, factor)
    relative, reciprocal = _read(torch.stack((pivot, rcond)))
    # Abstain if conditioning alone may cost half the working precision.
    if not math.isfinite(reciprocal) or reciprocal <= math.sqrt(torch.finfo(matrix.dtype).eps):
        raise ValueError("ill-conditioned moment")
    return factor, relative, reciprocal


def _fit_tile(teacher, fitted, order, matrix, factor, norm):
    """Solve for this tile and return its worst normwise backward error."""
    k = fitted.size(1)
    rhs = teacher.index_select(1, order) @ matrix[:, :k]
    fitted.copy_(_solve(factor[:k, :k], rhs.T).T)

    # Per output, measure ||B - VA||∞ / (||A||∞ ||V||∞ + ||B||∞).
    scale = norm * torch.linalg.vector_norm(fitted, ord=math.inf, dim=1)
    scale.add_(torch.linalg.vector_norm(rhs, ord=math.inf, dim=1))
    rhs.addmm_(fitted, matrix[:k, :k], alpha=-1)
    error = torch.linalg.vector_norm(rhs, ord=math.inf, dim=1)
    scale.masked_fill_((scale == 0) & (error == 0), 1.0)
    scale.masked_fill_(~torch.isfinite(scale), math.nan)
    return (error / scale).amax()


def _loss_tile(teacher, fitted, order, raw, damping):
    # Both the residual and raw moment are in retained-first order.
    residual = teacher.index_select(1, order)
    residual[:, :fitted.size(1)].sub_(fitted)
    loss = (residual @ raw).mul_(residual).sum()
    optimized = loss + damping * residual.square_().sum() if damping else loss
    return loss, optimized


def _layer_shape(W, H, device, dtype, bias=None):
    inputs = (W, H) if bias is None else (W, H, bias)
    for tensor in inputs:
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
            raise TypeError("layer inputs must be dense tensors")
        if tensor.device != device or tensor.dtype != dtype:
            raise ValueError(f"expected FP64 inputs on {device}")
    if W.ndim != 2 or not W.numel():
        raise ValueError("W must be a nonempty matrix")
    outputs, d = W.shape
    if H.shape != (d, d) or (bias is not None and bias.shape != (outputs,)):
        raise ValueError("moment or bias shape does not match W")
    return outputs, d


def _check_layer(W, H, bias=None):
    inputs = (W, H) if bias is None else (W, H, bias)
    if not _read(torch.stack([_finite(tensor) for tensor in inputs]).all()):
        raise ValueError("nonfinite layer input")
    symmetry = _read((H - H.T).abs_().amax())
    if symmetry != 0:
        raise ValueError("moment must be symmetric")
    return symmetry


def _check_psd(H, damping):
    """Screen the finite symmetric raw input once, independently of the shift.

    Run after preflight and before cloning or gathering H. The normalized
    matrix and the eigensolver's copy fit the two planned square buffers.
    Reserve backend solver scratch in MemoryPolicy as for Cholesky.
    """
    info = torch.finfo(H.dtype)
    tolerance = 64 * len(H) * info.eps
    scale, diagonal = _read(torch.stack((
        torch.maximum(-H.amin(), H.amax()), H.diagonal().amin(),
    )))
    context = f"raw scale={scale}, damping={damping}"
    if diagonal < 0:
        raise ValueError(f"negative raw variance ({context})")
    if 0 < scale < info.tiny or damping <= tolerance * scale or damping < info.tiny:
        raise ValueError(f"unreliable raw scale or damping ({context})")
    minimum = 0.0
    if scale:
        try:
            spectrum = torch.linalg.eigvalsh(H / scale)
        except RuntimeError as error:
            error.add_note(f"raw PSD check failed ({context})")
            raise
        minimum, maximum = _read(torch.stack((spectrum.amin(), spectrum.amax())))
        if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum < -tolerance:
            raise ValueError(
                f"raw PSD check failed ({context}, relative minimum={minimum}, "
                f"tolerance={tolerance})"
            )
    return PSDAudit(scale, minimum, tolerance, damping)


@torch.inference_mode()
def refit(
    W: torch.Tensor,
    H: torch.Tensor,
    deleted: Iterable[int],
    *,
    policy: TorchPolicy,
    damping: float = 0.0,
    allow_psd: bool = False,
    bias: torch.Tensor | None = None,
    export_dtype: torch.dtype = torch.float64,
) -> Refit:
    """Refit retained coordinates of W on H + damping * I with fixed bias.

    Supply the raw uncentered moment H, e.g. moment.raw, and pass any
    moment.damping explicitly. By default require a reliable SPD raw moment
    even for empty and full deletion. With allow_psd=True, require positive
    damping and a symmetric raw moment passing the FP64 PSD screen. The
    shifted system must still pass all solve checks. Return compact weights
    and summed losses. The fixed bias is returned as a detached view.
    The solve and residual check use FP64. For an explicit FP32 weight export,
    recompute both losses in FP64 on the stored coefficients, even at rank zero.
    """
    return _refit(
        W, H, deleted, policy=policy, damping=_damping(damping, allow_psd=allow_psd),
        bias=bias, export_dtype=export_dtype, check_psd=allow_psd,
    )


def _refit(W, H, deleted, *, policy, damping, bias, export_dtype, check_psd=False, psd=None):
    """Only the planner can reuse its own raw check across fits in one call."""
    device = _target(policy)
    outputs, d = _layer_shape(W, H, device, policy.dtype, bias)
    if export_dtype not in (torch.float64, torch.float32):
        raise ValueError("export_dtype must be FP64 or FP32")
    retained, removed = _partition(d, deleted)
    k = len(retained)
    # Reserve the simultaneous cast copy plus vector and diagnostic scratch.
    cast_bytes = 4 * outputs * k if export_dtype == torch.float32 else 0
    plan = _plan(
        "refit", d, outputs, policy, device, resident_inputs=("moment", "weights"),
        budgets=(len(removed),), rhs_width=policy.rhs_width,
        state=cast_bytes + 8 * (8 * d + 8 * min(outputs, policy.rhs_width) + 32),
        bias_bytes=0 if bias is None else bias.numel() * bias.element_size(),
    )
    # Allow for d-term dot products in the pivot and backward-error checks.
    # This screening threshold is separate from loss comparison tolerances.
    tolerance = 64 * d * torch.finfo(policy.dtype).eps
    with torch.autocast(device.type, enabled=False):
        symmetry = _check_layer(W, H, bias)
        if check_psd:
            psd = _check_psd(H, damping)

        # As in the exact refit, a retained-first order makes the leading
        # Cholesky block the desired factor while checking the full system.
        order = _indices(retained + removed, device)
        matrix = H.index_select(0, order).index_select(1, order)
        check_raw = damping > 0 and psd is None
        if check_raw:
            raw_factor, raw_pivot, raw_rcond = _checked_factor(matrix, tolerance)
            del raw_factor
        if damping:
            matrix.diagonal().add_(damping)
            if not _read(_finite(matrix.diagonal())):
                raise ValueError("damping overflow")
        factor, pivot, rcond = _checked_factor(matrix, tolerance)
        if check_raw:
            pivot, rcond = min(raw_pivot, pivot), min(raw_rcond, rcond)

        fitted = W.new_empty((outputs, k))
        raw_loss, optimized_loss, worst = W.new_zeros((3,)).unbind()
        if not removed:
            fitted.copy_(W)
        elif k:
            norm = torch.linalg.matrix_norm(matrix[:k, :k], ord=math.inf)
            for start in range(0, outputs, plan.rhs_width):
                tile = slice(start, start + plan.rhs_width)
                error = _fit_tile(W[tile], fitted[tile], order, matrix, factor, norm)
                worst = torch.maximum(worst, error)
        del factor

        if export_dtype != W.dtype:
            fitted = fitted.to(export_dtype)
            if k and not _read(_finite(fitted)):
                raise ValueError("nonfinite stored coefficients")
        if removed or export_dtype != W.dtype:
            # Reuse the gathered matrix for the raw objective. Restore its
            # diagonal from H rather than subtracting a rounded shift.
            if damping:
                matrix.diagonal().copy_(H.diagonal().index_select(0, order))
            for start in range(0, outputs, plan.rhs_width):
                tile = slice(start, start + plan.rhs_width)
                raw, optimized = _loss_tile(W[tile], fitted[tile], order, matrix, damping)
                raw_loss.add_(raw)
                optimized_loss.add_(optimized)

        raw, optimized, error = _read(torch.stack((raw_loss, optimized_loss, worst)))
        if not math.isfinite(error) or error > tolerance:
            raise ValueError("unreliable scaled refit residual")
        if not (0 <= raw <= optimized < math.inf):
            raise ValueError("nonfinite or invalid refit loss")
        audit = RefitAudit(device, W.dtype, plan, symmetry, pivot, rcond, error, tolerance,
                           1 + int(check_raw), psd)
        return Refit(retained, fitted, None if bias is None else bias.detach(),
                     raw, optimized, damping, audit)


class ScoreAudit(NamedTuple):
    device: torch.device
    dtype: torch.dtype
    plan: MemoryPlan
    relative_pivot: float
    rcond: float
    relative_tolerance: float
    uncertain_groups: tuple[tuple[int, ...], ...]
    rechecks: int


class StaticScores(NamedTuple):
    order: tuple[int, ...]
    scores: tuple[float, ...]
    audit: ScoreAudit


def _block_max(batch):
    return torch.linalg.vector_norm(batch, ord=math.inf, dim=(1, 2))


def _mask_blocks(batch, failed):
    """Replace invalid blocks with identity on device before the next operation."""
    batch.masked_fill_(failed[:, None, None], 0.0)
    batch.diagonal(dim1=1, dim2=2).masked_fill_(failed[:, None], 1.0)


def _checked_blocks(blocks, tolerance):
    # Sanitize nonfinite inputs before Cholesky. Keep failures on device
    # until all scores can be checked together at the host boundary.
    failed = ~torch.isfinite(_block_max(blocks))
    _mask_blocks(blocks, failed)
    lower, info = torch.linalg.cholesky_ex(blocks, check_errors=False)
    failed.logical_or_(info != 0)
    _mask_blocks(lower, failed)
    pivot = lower.diagonal(dim1=1, dim2=2).amin(dim=1)
    scale = blocks.diagonal(dim1=1, dim2=2).amax(dim=1)
    failed.logical_or_(~torch.isfinite(_block_max(lower)))
    failed.logical_or_(pivot <= (scale * tolerance).sqrt())
    _mask_blocks(lower, failed)
    return lower, failed


def _joint_scores(blocks, weights, tolerance):
    lower, failed = _checked_blocks(blocks, tolerance)
    # P_JJ = C C.T. One triangular solve gives Y = C^-1 W_J.T, whose
    # squared Frobenius norm is the joint deletion score.
    solved = torch.linalg.solve_triangular(lower, weights, upper=False)
    norm = torch.linalg.matrix_norm(lower, ord=math.inf)
    scale = norm * _block_max(solved) + _block_max(weights)
    weights.baddbmm_(lower, solved, alpha=-1)
    error = _block_max(weights)
    failed.logical_or_(~torch.isfinite(scale) | ~torch.isfinite(error))
    failed.logical_or_(error > tolerance * scale)
    scores = solved.square_().sum(dim=(1, 2))
    # An SPD objective can vanish only for an all-zero weight group.
    failed.logical_or_((scores == 0) & (scale > 0))
    return scores.masked_fill_(failed, math.nan)


def _score_tile(W, factor, indices, width, tolerance):
    """Gather only the requested columns and diagonal precision blocks."""
    identity = W.new_zeros((indices.numel(), W.size(1)))
    identity.scatter_(1, indices[:, None], 1.0)
    z = torch.linalg.solve_triangular(factor, identity.T, upper=False).T
    del identity
    if width == 1:
        precision = z.square_().sum(dim=1)
        failed = ~torch.isfinite(precision) | (precision <= 0)
        precision.masked_fill_(failed, 1.0)
        columns = W.index_select(1, indices)
        nonzero = torch.linalg.vector_norm(columns, ord=math.inf, dim=0) > 0
        scores = columns.div_(precision.sqrt_()).square_().sum(dim=0)
        return scores.masked_fill_(failed | (nonzero & (scores == 0)), math.nan)

    z = z.reshape(-1, width, W.size(1))
    blocks = torch.bmm(z, z.transpose(1, 2))
    del z
    # Pack each group as a column-major (width, outputs) RHS.
    columns = W.index_select(1, indices).reshape(W.size(0), -1, width)
    weights = columns.transpose(0, 1).contiguous().transpose(1, 2)
    del columns
    return _joint_scores(blocks, weights, tolerance)


@torch.inference_mode()
def shared_static_order(
    W: torch.Tensor,
    H: torch.Tensor,
    groups,
    *,
    policy: TorchPolicy,
) -> StaticScores:
    """Score each equal-width group against the supplied FP64 moment H.

    Factor H once. rhs_width limits the number of identity columns in a
    tile, or the number of output rows for a single all-coordinate group.
    Scores are returned in original label order. Unresolved numerical ties
    use group IDs and are reported in the audit. No automatic rechecks.
    """
    device = _target(policy)
    outputs, d = _layer_shape(W, H, device, policy.dtype)
    groups = validate_groups(groups, d)
    plan = _score_plan(outputs, d, groups, policy, device, ("moment", "weights"))
    return _static_scores(W, H, groups, plan)


def _score_plan(outputs, d, groups, policy, device, resident_inputs):
    width = len(groups[0])
    # Never solve for the entire inverse triangular factor, even if the
    # budget would allow a tile containing every identity column.
    rhs = policy.rhs_width if len(groups) == 1 else min(policy.rhs_width, d - width)
    # Reserve vector scratch for condition probes and per-block diagnostics.
    return _plan(
        "scores", d, outputs, policy, device, resident_inputs=resident_inputs,
        precision="fp32" if policy.dtype == torch.float32 else "fp64",
        group_width=width, rhs_width=rhs, state=8 * (8 * d + 32),
    )


def _static_scores(W, H, groups, plan):
    device, d, width = W.device, plan.inputs, plan.group_width
    tolerance = 64 * d * torch.finfo(W.dtype).eps
    with torch.autocast(device.type, enabled=False):
        _check_layer(W, H)
        factor, pivot, rcond = _checked_factor(H, tolerance)
        scores = W.new_zeros((len(groups),))
        tile = plan.rhs_width
        if len(groups) == 1:
            # Complete deletion costs tr(W H W.T). No precision block needed.
            for start in range(0, plan.outputs, tile):
                scores.add_((W[start:start + tile] @ factor).square_().sum())
            nonzero = (W.amin() < 0) | (W.amax() > 0)
            scores.masked_fill_(nonzero & (scores == 0), math.nan)
        else:
            ids = coordinates(groups, range(len(groups)))
            indices = _indices(ids, device)
            for start in range(0, d, tile):
                values = _score_tile(W, factor, indices[start:start + tile], width, tolerance)
                first = start // width
                scores[first:first + len(values)].copy_(values)

        # One compact transfer. The relative band estimates roundoff in
        # solves and reductions, separate from the test comparison tolerances.
        values = tuple(_read(scores))
        relative = 64 * max(d, plan.outputs) * torch.finfo(W.dtype).eps / rcond
        order, uncertain = rank_scores(values, relative)
        audit = ScoreAudit(device, W.dtype, plan, pivot, rcond, relative, uncertain, 0)
        return StaticScores(order, values, audit)


class CurveAudit(NamedTuple):
    """Diagnostics for one distinct order. No factor is retained for export."""

    device: torch.device
    dtype: torch.dtype
    plan: MemoryPlan
    relative_pivot: float
    rcond: float
    relative_tolerance: float
    max_relative_drop: float
    factorizations: int = 1


class LossCurve(NamedTuple):
    order: tuple[int, ...]
    losses: tuple[float, ...]
    audit: CurveAudit


def _prefix_losses(energies, width, nonzero, tolerance):
    """Reduce from the deleted end and check the whole curve on device."""
    report = energies.new_zeros((len(nonzero) + 2,))
    losses = report[:-1]
    # The first b*r reversed columns are exactly the r deleted groups.
    # Keep rank zero explicit. Never subtract a retained norm from the total.
    tails = torch.cumsum(energies.flip((0,)), dim=0)
    losses[1:].copy_(tails[width - 1::width])

    # For SPD H a prefix that deletes a nonzero column cannot cost zero.
    # Compare adjacent ranks on their own scale so a huge final loss cannot
    # hide a regression in the small prefixes. Preserve all reported losses.
    before, after = losses[:-1], losses[1:]
    invalid = ~_finite(losses) | (losses < 0).any() | ((after == 0) & nonzero).any()
    scale = torch.maximum(before, after)
    scale.masked_fill_(scale == 0, 1.0)
    drop = ((before - after) / scale).amax().clamp_min_(0)
    report[-1].copy_(drop.masked_fill(invalid, math.nan))

    # One compact host read for the losses and diagnostic combined.
    values = _read(report)
    worst = values.pop()
    if not math.isfinite(worst):
        raise ValueError("invalid prefix loss or energy outside FP64 range")
    if worst > tolerance:
        raise ValueError("material decrease in prefix losses")
    return tuple(values), worst


def _sweep_order(W, H, groups, order, plan):
    # Reverse only the group order. Within each group the supplied original
    # coordinate IDs stay together, even when they are noncontiguous.
    indices = _indices(coordinates(groups, reversed(order)), W.device)
    matrix = H.index_select(0, indices).index_select(1, indices)
    eps = torch.finfo(W.dtype).eps
    factor, pivot, rcond = _checked_factor(matrix, 64 * plan.inputs * eps)
    del matrix

    energies = W.new_zeros((plan.inputs,))
    for start in range(0, plan.outputs, plan.rhs_width):
        tile = W[start:start + plan.rhs_width].index_select(1, indices)
        energies.add_(torch.mm(tile, factor).square_().sum(dim=0))
        del tile
    del factor

    maxima = torch.linalg.vector_norm(W, ord=math.inf, dim=0).index_select(0, indices)
    nonzero = maxima.reshape(-1, plan.group_width).amax(dim=1).flip((0,)) > 0
    tolerance = 64 * max(plan.inputs, plan.outputs) * eps
    losses, drop = _prefix_losses(energies, plan.group_width, nonzero, tolerance)
    audit = CurveAudit(W.device, W.dtype, plan, pivot, rcond, tolerance, drop)
    return LossCurve(order, losses, audit)


@torch.inference_mode()
def sweep_orders(
    W: torch.Tensor, H: torch.Tensor, groups, orders, *, policy: TorchPolicy,
) -> tuple[LossCurve, ...]:
    """Score each distinct order once, returning curves in request order.

    As for shared_static_order, supply the effective SPD moment H. For an
    explicitly damped objective this is H0 + eta * I. No shift is added here.
    W and H stay on the selected device. Duplicate orders share one result.
    Only the compact curves and audits survive each sweep. The memory plan
    counts numeric payloads. Reserve Python overhead in host_workspace_bytes.
    """
    device = _target(policy)
    outputs, d = _layer_shape(W, H, device, policy.dtype)
    groups = validate_groups(groups, d)
    orders = tuple(validate_order(order, len(groups)) for order in orders)
    if not orders:
        raise ValueError("at least one deletion order is required")
    distinct = dict.fromkeys(orders)

    # Plan one active sweep, plus prior host curves and the CUDA diagnostic.
    # Vector scratch covers condition probes, reversal and the scan checks.
    memory = policy.memory
    extra = (len(distinct) - 1) * (len(groups) + 1) + int(device.type == "cuda")
    memory = memory._replace(host_workspace_bytes=memory.host_workspace_bytes + 8 * extra)
    plan = _plan(
        "curve", d, outputs, policy._replace(memory=memory), device,
        resident_inputs=("moment", "weights"), group_width=len(groups[0]),
        rhs_width=policy.rhs_width, state=8 * (8 * d + 32),
    )
    with torch.autocast(device.type, enabled=False):
        _check_layer(W, H)
        for order in distinct:
            distinct[order] = _sweep_order(W, H, groups, order, plan)
    return tuple(distinct[order] for order in orders)


def sweep_losses(
    W: torch.Tensor, H: torch.Tensor, groups, order, *, policy: TorchPolicy,
) -> LossCurve:
    """Return one FP64 loss at each whole-group deletion rank, including zero.

    Supply the same effective H as for sweep_orders. Scoring costs one full
    factorization and no coefficient fits. To stream a requested rank r,
    call refit on the original W and raw H0 with coordinates(groups, order[:r])
    and the original damping. Its audit counts the extra factorization
    (two with damping, including validation of H0). Release each fit after use.
    """
    return sweep_orders(W, H, groups, (order,), policy=policy)[0]


@torch.inference_mode()
def greedy_order(
    W: torch.Tensor,
    H: torch.Tensor,
    groups,
    *,
    policy: TorchPolicy,
    max_steps: int = 256,
    rebase_interval: int = 32,
):
    """Generate an unguarded order and sweep its losses on the original layer.

    Supply the effective SPD moment as for sweep_losses. A call needs one
    decision per group and fails before allocation if max_steps is too small.
    Rebuild from the original layer every rebase_interval deletions and retry
    failed updates once. Inspect audit for uncertain ranks, rebases and drift.
    For guarded selection, pass the returned order as candidate to plan.
    """
    from ._torch_greedy import generate

    return generate(W, H, groups, policy, max_steps, rebase_interval)


@torch.inference_mode()
def plan(
    W: torch.Tensor,
    H: torch.Tensor,
    groups,
    budgets: Iterable[int],
    *,
    policy: TorchPolicy,
    candidate=None,
    window_size: int | None = None,
    guard: str = "two_pass",
    numerical: NumericalPolicy = NumericalPolicy(),
    damping: float = 0.0,
    allow_psd: bool = False,
    bias: torch.Tensor | None = None,
    export_dtype: torch.dtype = torch.float64,
    profile: bool = False,
):
    """Guard a supplied order or restricted windows, or use static scoring alone.

    Set window_size to 1–8 for consecutive conditional windows instead of
    supplying a candidate. The full layer determines all guarded losses.
    Pass original FP64 W, raw H, fixed bias and explicit damping. With
    policy.dtype=torch.float32, score and sweep in FP32, replay uncertain
    cases from these FP64 inputs and inspect audit.fp32. Never supply an
    upcast rounded moment as the reference. Fits always solve in FP64.
    fits[r].optimized_loss evaluates the coefficients actually exported at r.
    For rank-deficient calibration, set allow_psd=True with FP64 planning
    and positive damping. See audit.psd for the raw spectral check. Scores,
    proposals, curves, rechecks and export vetoes use H + damping * I.
    The guard concerns that metric only. Inspect fits[r].raw_loss for
    calibration error against the original teacher after any storage cast.
    Enable profile for synchronized, exclusive stage timings in seconds.
    """
    from ._torch_plan import build_plan

    return build_plan(
        W, H, groups, budgets, policy=policy, candidate=candidate, guard=guard,
        numerical=numerical, damping=damping, bias=bias, export_dtype=export_dtype,
        profile=profile, window_size=window_size, allow_psd=allow_psd,
    )
