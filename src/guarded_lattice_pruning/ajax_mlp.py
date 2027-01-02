"""Optional FP64 operations for one bias-free, gated text MLP."""

from collections.abc import Iterable
from typing import NamedTuple

import torch
from torch.nn import functional as F

from . import torch_backend as backend
from .reconstruction import _partition


def _check_tensor(tensor, device):
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
        raise TypeError("expected a dense tensor")
    if tensor.device != device or tensor.dtype != torch.float64:
        raise ValueError(f"expected FP64 tensors on {device}")


def _gated(x, gate, up):
    return F.silu(F.linear(x, gate)) * F.linear(x, up)


class CompactMLP(NamedTuple):
    """The compact producer rows and the matching down projection in the fit."""

    gate: torch.Tensor
    up: torch.Tensor
    fit: backend.Refit
    calibration: backend.MomentAudit

    @property
    def down(self):
        return self.fit.weights

    @property
    def retained(self):
        return self.fit.retained

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the MLP branch, preserving all leading token dimensions."""
        _check_tensor(x, self.gate.device)
        if x.ndim == 0 or x.size(-1) != self.gate.size(1):
            raise ValueError("input must end in the residual width")
        with torch.autocast(x.device.type, enabled=False):
            return F.linear(_gated(x, self.gate, self.up), self.down)


def _products(batches, gate, up, chunk_rows):
    for batch in batches:
        rows, mask = backend._batch(batch, gate.device)
        if rows.dtype != gate.dtype or rows.size(1) != gate.size(1):
            raise ValueError("expected FP64 calibration rows of the residual width")
        for start in range(0, len(rows), chunk_rows):
            tile = slice(start, start + chunk_rows)
            # Each token is independent. The collector zeros masked products
            # before any cross-token reduction, including nonfinite padding.
            yield _gated(rows[tile], gate, up), None if mask is None else mask[tile]


@torch.inference_mode()
def compact_gated_mlp(
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    batches: Iterable[torch.Tensor | tuple[torch.Tensor, torch.Tensor]],
    retained: Iterable[int],
    *,
    policy: backend.TorchPolicy,
    up_retained: Iterable[int] | None = None,
) -> CompactMLP:
    """Refit down on the full SiLU(gate(x)) * up(x) moment, then slice producers.

    Supply FP64 matrices on the target device. Batches contain token rows
    or (rows, boolean validity mask) pairs. The retained set determines both
    producers in original channel order. If an independent up selection is
    supplied it must describe the same set. The raw moment must be reliable
    and positive definite, including when keeping every channel.

    The backend plans the moment and refit. Reserve space separately for
    caller-owned tensors, the gated tiles and the compact producers.
    """
    device = backend._target(policy)
    if policy.stage_from_cpu:
        raise ValueError("gated calibration requires inputs on the target device")
    for weight in (gate, up, down):
        _check_tensor(weight, device)
    if gate.ndim != 2 or not gate.numel():
        raise ValueError("gate must be a nonempty matrix")
    width, hidden = gate.shape
    if up.shape != gate.shape or down.shape != (hidden, width):
        raise ValueError("expected gate and up [expansion, hidden] and down [hidden, expansion]")

    deleted, ids = _partition(width, retained)
    if not ids:
        raise ValueError("retain at least one channel")
    if up_retained is not None and _partition(width, up_retained)[1] != ids:
        raise ValueError("gate and up must retain the same channel IDs")
    if not backend._read(backend._finite(gate) & backend._finite(up)):
        raise ValueError("nonfinite producer weights")

    products = _products(batches, gate, up, policy.chunk_rows)
    raw, _, audit = backend.calibration_moment(products, policy=policy)
    fit = backend.refit(down, raw, deleted, policy=policy)
    del raw
    index = backend._indices(fit.retained, device)
    return CompactMLP(gate.index_select(0, index), up.index_select(0, index), fit, audit)
