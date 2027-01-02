"""Optional FP64 calibration for a reviewed PyTorch environment.

This example uses a stream of CPU matrices and a 1 GiB host limit.

    policy = TorchPolicy("cpu", MemoryPolicy(free_gpu_bytes=0, host_cap_bytes=1 << 30))
    result = calibration_moment(batches, policy=policy)
    print(result.raw.shape, result.audit.valid_rows)
"""

from collections.abc import Iterable
import math
import re
from typing import NamedTuple

import torch

from .gpu_memory import (
    MemoryPlan, MemoryPolicy, _check_integer, _check_policy, estimate_workspace,
)


class TorchPolicy(NamedTuple):
    """Use CPU or a specific CUDA device, e.g. "cuda:0".

    Inputs must already be on the target unless stage_from_cpu is set for
    CUDA. Include caller-owned batches and any other resident storage in
    host_workspace_bytes or other_model_bytes. Reserve backend scratch in
    the memory policy. CPU execution uses the host cap and needs no GPU.
    """

    device: str
    memory: MemoryPolicy
    dtype: torch.dtype = torch.float64
    chunk_rows: int = 256
    stage_from_cpu: bool = False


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


def _target(policy):
    if not isinstance(policy, TorchPolicy):
        raise TypeError("policy must be a TorchPolicy")
    _check_policy(policy.memory)
    _check_integer("chunk_rows", policy.chunk_rows, 1)
    if policy.dtype != torch.float64:
        raise ValueError("calibration requires FP64")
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


def _plan(width, policy, device):
    memory = policy.memory
    # Reserve scalar storage for the int64 counter, extrema, finite checks
    # and final status. The masked tile uses the planner's conversion and
    # selection buffers, with the index allowance covering mask reduction.
    state = 64
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        memory = memory._replace(
            free_gpu_bytes=min(free, memory.free_gpu_bytes),
            allocator_bytes=memory.allocator_bytes + state,
        )
    else:
        memory = memory._replace(host_workspace_bytes=memory.host_workspace_bytes + state)
    plan = estimate_workspace(
        "moment", width, 1, policy=memory, device=device.type, chunk_rows=policy.chunk_rows,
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
    # Both reductions propagate NaN. Avoid a square mask the size of H.
    low, high = torch.aminmax(tensor)
    return torch.isfinite(low) & torch.isfinite(high)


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
    if type(damping) not in (int, float):
        raise TypeError("damping must be a real number")
    if not math.isfinite(damping) or damping < 0:
        raise ValueError("damping must be finite and nonnegative")

    converted = transferred = 0
    plan = None
    with torch.autocast(device.type, enabled=False):
        for batch in batches:
            rows, mask = _batch(batch, source)
            width = rows.size(1)
            if plan is None:
                plan = _plan(width, policy, device)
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
        return Moment(raw, float(damping), audit)
