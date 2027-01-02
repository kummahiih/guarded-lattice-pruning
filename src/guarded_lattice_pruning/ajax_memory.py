"""Integer-only preflight for a sequence of gated Ajax text blocks."""

from collections.abc import Iterable, Mapping
from fractions import Fraction
from types import MappingProxyType
from typing import NamedTuple

from .evaluation import matched_budgets
from .filtration import _validate_window_size
from .gpu_memory import (
    MemoryPlan, MemoryPolicy, _check_integer, _check_policy, _tile_width, estimate_workspace,
)


class AjaxBudget(NamedTuple):
    """Per-block saving, FP64 down fit and BF16 three-projection export."""

    deleted_groups: int
    retained_width: int
    saved_weights: int
    fit_bytes: int
    export_bytes: int


class AjaxWorkspace(NamedTuple):
    """Last-block peaks include all earlier staged exports, with one active workspace."""

    blocks: int
    groups: int
    budgets: tuple[AjaxBudget, ...]
    phases: Mapping[str, MemoryPlan]
    export_bytes: int
    disk_written_bytes: int

    @property
    def peak_gpu(self) -> MemoryPlan:
        return max(self.phases.values(), key=lambda p: p.total_gpu_bytes)

    @property
    def peak_host(self) -> MemoryPlan:
        return max(self.phases.values(), key=lambda p: p.host_bytes)

    @property
    def peak_temp_bytes(self) -> int:
        return max(p.temp_bytes for p in self.phases.values())

    @property
    def headroom(self) -> Mapping[str, int]:
        margins = [p.headroom for p in self.phases.values()]
        return MappingProxyType({name: min(m[name] for m in margins) for name in margins[0]})

    @property
    def limiting_resource(self) -> str:
        """The tightest constraint in absolute bytes, including any shortfall."""
        margins = self.headroom
        return min(margins, key=margins.get)

    @property
    def limiting_phase(self) -> str:
        name = self.limiting_resource
        return min(self.phases.values(), key=lambda p: p.headroom[name]).stage

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(f"{p.stage}: {r}" for p in self.phases.values() for r in p.reasons)

    @property
    def accepted(self) -> bool:
        return not self.reasons


def estimate_ajax_workspace(
    intermediate: int,
    hidden: int,
    *,
    policy: MemoryPolicy,
    adapter_rank: int,
    group_width: int = 32,
    requests: Iterable[Fraction] = (Fraction(1, 8),),
    alignment: int = 1,
    blocks: int = 1,
    rows: int | None = None,
    chunk_rows: int = 256,
    rhs_width: int = 256,
    window_size: int = 4,
    window_batch: int = 256,
    shifted: bool = False,
    retention: str = "stream",
    other_export_bytes: int = 0,
) -> AjaxWorkspace:
    """Size a CUDA schedule before loading any block. All counts are estimates.

    Measure free space after unrelated resident layers and context, before
    staging the first block. Include those residents in policy. Reserve host
    overhead and any extra model state there too. adapter_rank bounds one
    FP32 LoRA pair per projection (zero for a block with no targets).

    Fold into FP64 weights, process one block at a time and write one BF16
    variant at a time. "retain" keeps all distinct FP64 fits for this block
    on device. "stream" stages them on disk until this block is exported.
    All variant exports accumulate. Include headers and pass-through tensors
    for the entire run in other_export_bytes. No input files are copied to disk.
    Use the selected calibration chunk for both producers and the collector,
    and each optimizer stage's own rhs_width (window batch for windows).
    """
    _check_policy(policy)
    for name, value in (("hidden", hidden), ("blocks", blocks), ("chunk_rows", chunk_rows),
                        ("rhs_width", rhs_width), ("window_batch", window_batch)):
        _check_integer(name, value, 1)
    if rows is not None:
        _check_integer("rows", rows, 1)
    _check_integer("adapter_rank", adapter_rank, 0)
    _check_integer("other_export_bytes", other_export_bytes, 0)
    _validate_window_size(window_size)
    if type(shifted) is not bool:
        raise TypeError("shifted must be a boolean")
    if retention not in ("retain", "stream"):
        raise ValueError("retention must be 'retain' or 'stream'")

    d, h = intermediate, hidden
    matched = matched_budgets(d, (group_width,), alignment, requests=requests)
    groups = d // group_width
    ranks = tuple(sorted(matched.deleted_groups(group_width)))
    budgets = tuple(
        AjaxBudget(rank, d - rank * group_width, 3 * h * rank * group_width,
                   8 * h * (d - rank * group_width), 6 * h * (d - rank * group_width))
        for rank in ranks
    )
    largest = budgets[0]
    block_export = sum(b.export_bytes for b in budgets)
    exports = blocks * block_export + other_export_bytes
    prior = policy.temp_workspace_bytes + exports - block_export
    phases = {}

    def phase(name, gpu, host, assumption, *, temp=prior, gpu_row=None, host_row=None):
        resident = dict(other_model=policy.other_model_bytes, context=policy.context_bytes)
        gpu = dict(gpu, allocator=policy.allocator_bytes, solver=policy.solver_bytes)
        host = dict(host, workspace=policy.host_workspace_bytes)
        chunk = 0
        if gpu_row is not None:
            limit = chunk_rows if rows is None else min(rows, chunk_rows)
            chunk = _tile_width(limit, 1, policy, resident, gpu, host, temp, gpu_row, host_row)
            gpu.update((key, chunk * size) for key, size in gpu_row.items())
            host.update((key, chunk * size) for key, size in host_row.items())
        precision = "bf16" if name in ("shard", "export") else "fp64"
        phases[name] = MemoryPlan(
            name, d, h, precision, group_width, chunk, 0, ranks, retention, (assumption,), policy,
            MappingProxyType(resident), MappingProxyType(gpu), MappingProxyType(host), temp,
        )

    square, down = 8 * d * d, 8 * d * h
    pair = adapter_rank * (d + h)
    source = dict(bf16_projections=6 * d * h, adapter_factors=3 * 4 * pair)
    phase("shard", source, source, "Stage one BF16 block and its FP32 factors.")
    teacher = dict(producers=2 * down, weights=down)
    phase("adapter", dict(source | teacher, widened_pair=8 * pair, delta=down if pair else 0),
          {}, "Fold one FP64 update at a time, in place on the widened block.")

    # Stage hidden rows only. Two branch results, their product and the
    # collector's masked copy can be live together on the device.
    inputs = dict(input_rows=8 * h, mask=1)
    phase("calibration", dict(teacher, moment=square, state=64), {},
          "FP64 residual inputs and boolean mask, in-place raw moment.",
          gpu_row=dict(inputs, gate=8 * d, up=8 * d, product=8 * d, valid_rows=8 * d, padding=1),
          host_row=inputs)

    # The optimizer already counts the down weights, one working moment,
    # gathers, factors and fits. Reserve the remaining live buffers before
    # selecting tiles, then expose their individual sizes in the breakdown.
    summaries = 8 * (8 * (groups + 1) + 2 * len(ranks))
    for stage in ("scores", "windows", "curve", "refit"):
        gpu = dict(producers=2 * down, diagnostics=8 * (8 * d + 32))
        host = dict(summaries_kept=summaries)
        options = {}
        tile = rhs_width
        if shifted and stage != "refit":
            # The raw and effective moments coexist until both orders have
            # been scored. Refit shifts its own gathered copy in place.
            gpu["shifted_moment"] = square
        if stage == "scores":
            tile = min(rhs_width, d - group_width)
        elif stage == "windows":
            q = min(window_size, groups)
            host["templates"] = gpu["templates"] = 8 * q * (1 << (q - 1))
            tile = window_batch
            options.update(window_size=window_size)
        elif stage == "curve":
            host["diagnostic"] = 8
        else:
            # Eight FP64 diagnostic values per output row in the chosen tile.
            options.update(budgets=ranks, retention=retention, extra_bytes_per_unit=64)
        reserved = policy._replace(
            allocator_bytes=policy.allocator_bytes + sum(gpu.values()),
            host_workspace_bytes=policy.host_workspace_bytes + sum(host.values()),
            temp_workspace_bytes=prior,
        )
        plan = estimate_workspace(stage, d, h, group_width=group_width, policy=reserved,
                                  rhs_width=tile, **options)
        gpu.update(plan.additional_gpu)
        gpu["allocator"] = policy.allocator_bytes
        host.update(plan.host)
        host["workspace"] = policy.host_workspace_bytes
        phases[stage] = plan._replace(
            policy=policy, additional_gpu=MappingProxyType(gpu), host=MappingProxyType(host),
            budgets=ranks, retention=retention,
        )

    # Release the moments and the full down matrix. Stage only one compact
    # set of weights at a time, keeping any other requested fits on device.
    refit = phases["refit"]
    spool = refit.temp_bytes - prior
    fits = refit.additional_gpu["fits"]
    indices = 8 * largest.retained_width
    live = dict(producers=2 * down, fits=fits, bf16_output=largest.export_bytes)
    phase("conversion", dict(live, compact_producers=2 * largest.fit_bytes, indices=indices),
          dict(indices=indices, fit=refit.host.get("fit", 0)),
          "Cast compact FP64 producers and down fit to BF16.", temp=refit.temp_bytes)
    phase("export", live, dict(bf16_output=largest.export_bytes),
          "Copy one BF16 variant to host. Reclaim streamed fits after the block commits.",
          temp=refit.temp_bytes + block_export)

    return AjaxWorkspace(blocks, groups, budgets, MappingProxyType(phases), exports,
                         exports + blocks * spool)
