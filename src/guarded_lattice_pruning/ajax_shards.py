"""Standard-library verification of immutable, generated Ajax Safetensors shards."""

from math import prod
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

from .ajax_inventory import AjaxInventory, LoRA, Tensor, _BYTES, inspect_ajax_inventory
from .artifact_manifest import _fields, _parse_json, _verify_file
from .gpu_memory import MemoryPlan, MemoryPolicy, _check_integer, _check_policy


def _storage_bytes(tensor: Tensor) -> int:
    return prod(tensor.shape) * _BYTES[tensor.dtype]


def _check_shard(path, size, tensors):
    # The pinned descriptions determine the only possible header length.
    # Check the on-disk prefix before using it as a read size.
    payload = sum(_storage_bytes(t) for t in tensors)
    with path.open("rb") as stream:
        prefix = stream.read(8)
        n = int.from_bytes(prefix, "little")
        if (len(prefix) != 8 or not 2 <= n <= 8 << 20 or n % 8
                or n != size - 8 - payload):
            raise ValueError("invalid Safetensors header length")
        raw = stream.read(n)
    if len(raw) != n or not raw.startswith(b"{") or not raw.rstrip(b" ").endswith(b"}"):
        raise ValueError("invalid Safetensors header padding")
    header = _parse_json(raw, max_digits=11)
    if not isinstance(header, dict):
        raise ValueError("expected a Safetensors header object")
    if "__metadata__" in header and header.pop("__metadata__") != {"format": "pt"}:
        raise ValueError("unexpected Safetensors metadata")
    if header.keys() != {t.name for t in tensors}:
        raise ValueError("Safetensors keys disagree with the shard inventory")

    spans = []
    for tensor in tensors:
        entry = header[tensor.name]
        _fields(entry, ("dtype", "shape", "data_offsets"))
        shape = entry["shape"]
        if entry["dtype"] != tensor.dtype:
            raise ValueError("Safetensors dtype mismatch")
        if shape != list(tensor.shape) or any(type(n) is not int for n in shape):
            raise ValueError("Safetensors shape mismatch")
        offsets = entry["data_offsets"]
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(x) is not int for x in offsets)):
            raise ValueError("invalid Safetensors offsets")
        start, end = offsets
        if not 0 <= start < end <= payload or end - start != _storage_bytes(tensor):
            raise ValueError("Safetensors range outside payload or wrong byte count")
        spans.append((start, end))

    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError("gap or overlap in Safetensors ranges")
        cursor = end
    if cursor != payload:
        raise ValueError("unclaimed Safetensors payload")


def verify_ajax_shards(
    root: str | Path, manifest_path: str | Path, *, trusted_sha256: str,
) -> AjaxInventory:
    """Authenticate every byte and layout, including unselected tensors.

    Supply the external manifest pin and keep the staging tree immutable
    under trusted parents through the last tensor read, as in GLP-16.
    File verification alone does not grant permission to load real artifacts.
    """
    root = Path(root)
    inventory = inspect_ajax_inventory(root, manifest_path, trusted_sha256=trusted_sha256)
    by_shard = {}
    for tensor in inventory.tensors:
        by_shard.setdefault(tensor.shard, []).append(tensor)
    try:
        for file in inventory.files:
            if file.role in ("weights", "adapter_weights"):
                _verify_file(root, file)
                _check_shard(root / file.path, file.size_bytes, by_shard[file.path])
    except OSError as error:
        raise ValueError("cannot read local Ajax shard") from error
    holds = tuple(h for h in inventory.holds if h != "payload hashes unverified")
    return inventory._replace(holds=holds)


class BlockPlan(NamedTuple):
    projections: tuple[Tensor, Tensor, Tensor]
    folded: tuple[LoRA, ...]
    remaining: tuple[LoRA, ...]
    memory: MemoryPlan
    selected: tuple[Tensor, ...]


def plan_ajax_block(
    inventory: AjaxInventory, block_id: int, *, memory: MemoryPolicy, device: str,
) -> BlockPlan:
    """Estimate one read from descriptors alone. This grants no payload access."""
    _check_policy(memory)
    _check_integer("block_id", block_id, 0)
    if device not in ("cpu", "cuda"):
        raise ValueError("expected cpu or cuda storage")
    if block_id >= len(inventory.blocks):
        raise ValueError("unknown text block")
    block = inventory.blocks[block_id]
    projections = (block.gate, block.up, block.down)
    # A block may also contain attention adapters. Select by exact target.
    updates = tuple(u for u in inventory.adapters if u.target in projections)
    remaining = tuple(u for u in inventory.adapters if u.target not in projections)
    selected = projections + tuple(t for u in updates for t in (u.a, u.b))

    # Stage one source tensor at a time. Charge the largest single file
    # mapping conservatively, even though only selected tensors are touched.
    paths = {t.shard for t in selected}
    staging = max(map(_storage_bytes, selected))
    host = dict(
        workspace=memory.host_workspace_bytes,
        mapped_shard=max(f.size_bytes for f in inventory.files if f.path in paths),
        source=staging,
    )
    work = dict(
        projections=3 * 8 * inventory.hidden_size * inventory.intermediate_size,
        factors=8 * max((prod(u.a.shape) + prod(u.b.shape) for u in updates), default=0),
        diagnostics=256,
    )
    if device == "cuda":
        resident = dict(other_model=memory.other_model_bytes, context=memory.context_bytes)
        gpu = dict(work, source=staging, allocator=memory.allocator_bytes,
                   solver=memory.solver_bytes)
    else:
        host.update(work)
        resident, gpu = {}, {}
    plan = MemoryPlan(
        "ajax_reader", inventory.hidden_size, inventory.intermediate_size, "fp64",
        1, 0, 0, (), "retain", ("One mapping, one FP64 factor pair, in-place addmm.",),
        memory, MappingProxyType(resident), MappingProxyType(gpu), MappingProxyType(host),
        memory.temp_workspace_bytes,
    )
    return BlockPlan(projections, updates, remaining, plan, selected)
