"""Read and fold one generated Ajax text MLP on an explicit CPU or CUDA device."""

from pathlib import Path
from typing import NamedTuple

from safetensors import safe_open
import torch

from . import torch_backend as backend
from .ajax_inventory import LoRA, Tensor
from .ajax_shards import plan_ajax_block, verify_ajax_shards
from .gpu_memory import MemoryPlan, _check_integer


_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


class BlockAudit(NamedTuple):
    """Loaded descriptors include the original storage types before widening."""

    block_id: int
    source: str
    revision: str
    manifest_sha256: str
    verified_bytes: int
    device: torch.device
    dtype: torch.dtype
    loaded: tuple[Tensor, ...]
    folded: tuple[LoRA, ...]
    remaining: tuple[LoRA, ...]
    plan: MemoryPlan


class FoldedMLP(NamedTuple):
    """FP64 projections in original channel order, with no active MLP adapter."""

    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor
    audit: BlockAudit


def _load(handle, descriptor, device):
    raw = handle.get_tensor(descriptor.name)
    if (raw.device.type != "cpu" or raw.dtype != _DTYPES[descriptor.dtype]
            or tuple(raw.shape) != descriptor.shape):
        raise ValueError("loaded tensor disagrees with verified description")
    # Transfer in the source dtype, then widen on the target. All accepted
    # types are narrower than FP64, so no weight aliases the file mapping.
    return raw.to(device).double()


@torch.inference_mode()
def read_ajax_block(
    root: str | Path, manifest_path: str | Path, block_id: int, *,
    trusted_sha256: str, policy: backend.TorchPolicy,
) -> FoldedMLP:
    """Verify all generated shards and materialize just one MLP and its updates.

    Use a reviewed PyTorch and Safetensors environment and an immutable
    staging tree under trusted parents. Pass an independently trusted pin.
    Budget Python, parser and backend overhead in the memory policy.
    Keep audit.remaining active elsewhere in the teacher. Never reapply
    audit.folded to the returned projections.
    """
    _check_integer("block_id", block_id, 0)
    device = backend._target(policy)
    root = Path(root)
    inventory = verify_ajax_shards(root, manifest_path, trusted_sha256=trusted_sha256)
    memory = policy.memory
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        memory = memory._replace(free_gpu_bytes=min(free, memory.free_gpu_bytes))
    plan = plan_ajax_block(inventory, block_id, memory=memory, device=device.type)
    if not plan.memory.accepted:
        raise MemoryError(", ".join(plan.memory.reasons))

    weights = {}
    with torch.autocast(device.type, enabled=False):
        for shard in dict.fromkeys(t.shard for t in plan.projections):
            with safe_open(str(root / shard), framework="pt", device="cpu") as handle:
                for t in plan.projections:
                    if t.shard == shard:
                        weights[t] = _load(handle, t, device)
        if plan.folded:
            # The Ajax profile permits exactly one adapter shard.
            path = root / plan.folded[0].a.shard
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                for update in plan.folded:
                    a = _load(handle, update.a, device)
                    b = _load(handle, update.b, device)
                    weights[update.target].addmm_(b, a, alpha=float(update.scale))
                    del a, b
        if not backend._read(torch.stack([backend._finite(w) for w in weights.values()]).all()):
            raise ValueError("nonfinite effective projection")

    gate, up, down = (weights[t] for t in plan.projections)
    audit = BlockAudit(
        block_id, inventory.source, inventory.revision, inventory.manifest_sha256,
        sum(f.size_bytes for f in inventory.files), gate.device, gate.dtype,
        plan.selected, plan.folded, plan.remaining, plan.memory,
    )
    return FoldedMLP(gate, up, down, audit)
