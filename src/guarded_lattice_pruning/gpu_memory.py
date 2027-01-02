"""Plan one optimizer stage in integer bytes, without querying a device.

For example, assume 9 GiB free on a desktop GPU after loading H and W.
Leave 1 GiB free and allow 256 MiB for solver scratch.

>>> policy = MemoryPolicy(free_gpu_bytes=9 << 30, device_reserve_bytes=1 << 30,
...                       solver_bytes=256 << 20)
>>> plan = estimate_workspace("scores", 12288, 4096, policy=policy,
...                           resident_inputs=("moment", "weights"), group_width=8)
>>> plan.accepted, plan.rhs_width, plan.reasons
(True, 256, ())
"""

from collections.abc import Iterable, Mapping
from math import comb
from types import MappingProxyType
from typing import NamedTuple

from .filtration import _validate_window_size
from .planner import _requested_budgets


class MemoryPolicy(NamedTuple):
    """Snapshot and limits in bytes. The defaults illustrate the desktop caps.

    free_gpu_bytes is device-wide free space *after* resident allocations.
    device_reserve_bytes leaves some of it for other users of the device.
    other_model_bytes and context_bytes are already resident in this process.
    Exclude separately declared resident inputs from other_model_bytes.
    allocator_bytes and solver_bytes reserve additional GPU workspace.
    Include other host and temporary storage in the respective workspace fields.
    """

    free_gpu_bytes: int
    gpu_cap_bytes: int = 10 << 30
    host_cap_bytes: int = 20 << 30
    temp_cap_bytes: int = 100 << 30
    device_reserve_bytes: int = 0
    other_model_bytes: int = 0
    context_bytes: int = 0
    allocator_bytes: int = 0
    solver_bytes: int = 0
    host_workspace_bytes: int = 0
    temp_workspace_bytes: int = 0

    @property
    def usable_free_bytes(self):
        return max(0, self.free_gpu_bytes - self.device_reserve_bytes)


class MemoryPlan(NamedTuple):
    """Itemized peak bytes at the chosen tile, or the minimum tile on failure."""

    stage: str
    inputs: int
    outputs: int
    precision: str
    group_width: int
    chunk_rows: int
    rhs_width: int
    budgets: tuple[int, ...]
    retention: str
    assumptions: tuple[str, ...]
    policy: MemoryPolicy
    resident_gpu: Mapping[str, int]
    additional_gpu: Mapping[str, int]
    host: Mapping[str, int]
    temp_bytes: int

    @property
    def additional_gpu_bytes(self):
        return sum(self.additional_gpu.values())

    @property
    def total_gpu_bytes(self):
        return sum(self.resident_gpu.values()) + self.additional_gpu_bytes

    @property
    def host_bytes(self):
        return sum(self.host.values())

    @property
    def headroom(self) -> Mapping[str, int]:
        """Signed bytes remaining in each pool after this stage."""
        return MappingProxyType({
            "GPU process cap": self.policy.gpu_cap_bytes - self.total_gpu_bytes,
            "device free after reserve": self.policy.usable_free_bytes - self.additional_gpu_bytes,
            "host cap": self.policy.host_cap_bytes - self.host_bytes,
            "temporary disk cap": self.policy.temp_cap_bytes - self.temp_bytes,
        })

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(
            f"{name} exceeded by {-left} byte{'s' if left != -1 else ''}"
            for name, left in self.headroom.items() if left < 0
        )

    @property
    def accepted(self):
        return not self.reasons


def _check_integer(name, value, minimum):
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _check_policy(policy):
    if not isinstance(policy, MemoryPolicy):
        raise TypeError("policy must be a MemoryPolicy")
    for name, value in policy._asdict().items():
        _check_integer(name, value, 0)


def _fit_width(width, limit, fixed, per_unit):
    """Bound a tile by one memory pool, allowing for fixed costs alone to fail."""
    available = limit - sum(fixed.values())
    if available < 0:
        return 0
    if not per_unit:
        return width
    return min(width, available // sum(per_unit.values()))


def _tile_width(width, multiple, policy, resident, gpu, host, temp, gpu_unit, host_unit):
    """Choose one legal tile across all pools, reporting the minimum on refusal."""
    headroom = min(policy.gpu_cap_bytes - sum(resident.values()), policy.usable_free_bytes)
    width = _fit_width(width, headroom, gpu, gpu_unit)
    width = _fit_width(width, policy.host_cap_bytes, host, host_unit)
    if temp > policy.temp_cap_bytes:
        width = 0
    return max(multiple, width // multiple * multiple)


def estimate_workspace(
    stage: str,
    inputs: int,
    outputs: int,
    *,
    policy: MemoryPolicy,
    precision: str = "fp64",
    group_width: int = 1,
    rows: int | None = None,
    chunk_rows: int = 256,
    rhs_width: int = 256,
    window_size: int | None = None,
    resident_inputs: Iterable[str] = (),
    budgets: Iterable[int] = (),
    retention: str = "retain",
    device: str = "cuda",
    extra_bytes_per_unit: int = 0,
) -> MemoryPlan:
    """Choose the largest legal tile up to the requested width for one layer.

    * moment stages a host chunk in the target precision with a byte mask.
      The device selects valid rows into a second buffer and updates H in place.
      Omit rows for an unknown stream length.
    * scores solves for whole groups of identity columns at a time. For one
      group covering all inputs, rhs_width tiles the output rows of W @ L.
    * greedy retains dense precision and refitted weights. Budget a full
      rebuild from the gathered moment, plus one tile of whole groups for
      joint scores. rhs_width limits the score tile in input columns.
    * windows requires a window_size of 1–8 groups. rhs_width caps both
      simultaneous conditional windows and same-rank subset matrices. A
      shorter final window is processed separately. Logs use FP64.
    * curve and refit gather one order and tile the output rows. Allow full
      square work buffers even for a small retained system. Indices are int64.
      A curve stores one energy per input and one loss per rank, including zero.
    * refit retains distinct compact weight matrices on the device, or streams
      one at a time through host RAM to temporary disk with retention="stream".
      Disk holds all distinct raw matrices. No files are created.

    For stages using H and W, name "moment" and/or "weights" in resident_inputs
    if already on the device. Otherwise budget for fresh device allocations.
    For device="cpu", charge inputs and working buffers once to RAM without
    staging. Exclude these from host_workspace_bytes.
    extra_bytes_per_unit reserves additional scratch on the target per
    chosen row, column or matrix. Include fixed overhead in policy.
    A successful estimate does not reserve memory or guarantee allocation.
    """
    if stage not in ("moment", "scores", "greedy", "windows", "curve", "refit"):
        raise ValueError("unknown optimizer stage")
    if stage != "windows" and window_size is not None:
        raise ValueError("only windows accepts window_size")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cuda' or 'cpu'")
    if precision not in ("fp64", "fp32"):
        raise ValueError("precision must be 'fp64' or 'fp32'")
    if retention not in ("retain", "stream"):
        raise ValueError("retention must be 'retain' or 'stream'")
    _check_policy(policy)
    _check_integer("extra_bytes_per_unit", extra_bytes_per_unit, 0)
    for name, value in (
        ("inputs", inputs), ("outputs", outputs), ("group_width", group_width),
        ("chunk_rows", chunk_rows), ("rhs_width", rhs_width),
    ):
        _check_integer(name, value, 1)
    if rows is not None:
        _check_integer("rows", rows, 1)
    if inputs % group_width:
        raise ValueError("group_width must divide inputs")
    groups = inputs // group_width
    requested = tuple(_requested_budgets(budgets, groups))
    if stage != "refit" and (requested or retention == "stream"):
        raise ValueError("only refit produces requested fits")

    size = 8 if precision == "fp64" else 4
    column = inputs * size
    square = inputs * column
    resident, gpu = {}, {}
    if device == "cuda":
        resident.update(other_model=policy.other_model_bytes, context=policy.context_bytes)
        gpu.update(allocator=policy.allocator_bytes, solver=policy.solver_bytes)
    host = {"workspace": policy.host_workspace_bytes}
    temp = policy.temp_workspace_bytes
    new_inputs = {}
    if stage != "moment":
        new_inputs = {"moment": square, "weights": outputs * column}
        gpu.update(factor=square, indices=8 * inputs)
        if device == "cuda":
            host["indices"] = 8 * inputs
    for name in resident_inputs:
        if name not in new_inputs:
            raise ValueError(f"unavailable or duplicate resident input {name!r}")
        resident[name] = new_inputs.pop(name)
    gpu.update(new_inputs)

    # Each stage has just one variable tile dimension. Count fixed storage
    # once and express each tile buffer in bytes per row, column or matrix.
    multiple = 1
    host_unit = {}
    if stage == "moment":
        assumptions = ("One masked chunk at target precision, all rows valid, in-place H.",)
        width = chunk_rows if rows is None else min(rows, chunk_rows)
        gpu["moment"] = square
        host_unit = {"activations": column, "mask": 1}
        gpu_unit = {**host_unit, "valid_rows": column, "row_indices": 8}
    elif stage in ("scores", "greedy"):
        gpu["scores"] = groups * size
        if device == "cuda":
            host["scores"] = gpu["scores"]
        if stage == "scores" and groups == 1:
            assumptions = ("Complete deletion, one factor and tiled rows of W @ L.",)
            width = min(outputs, rhs_width)
            gpu_unit = {"gathered_weights": column, "transformed": column}
        else:
            multiple = group_width
            width = min(inputs, rhs_width)
            if width < multiple:
                raise ValueError("rhs_width must fit at least one group")
            # t/g blocks of shape (g, g) take t*g elements in total.
            gpu_unit = {
                "blocks": group_width * size, "block_factors": group_width * size,
                "gathered_weights": outputs * size, "block_solutions": outputs * size,
            }
            if stage == "scores":
                assumptions = ("One full factor with whole groups of identity columns per tile.",)
                gpu_unit.update(identity=column, solution=column)
            else:
                # Count the largest rebuild once. Shrinking updates and later
                # rebuilds reuse the same storage across sequential decisions.
                assumptions = ("Dense precision and fit rebuild, plus one joint score tile.",)
                weights = outputs * column
                gpu.update(
                    precision=square, identity=square, precision_solution=square,
                    gathered_moment=square, survivor_indices=8 * inputs,
                    fitted=weights, fit_rhs=weights, fit_solution=weights, fresh_fit=weights,
                )
    elif stage == "windows":
        _validate_window_size(window_size)
        q = min(window_size, groups)
        h = q * group_width
        # A rank contains at most 70 subsets per eight-group window. Only
        # charge that rank, with each matrix bounded by the largest block.
        subsets = comb(q, q // 2)
        width = min(rhs_width, (groups // q) * subsets)
        assumptions = (
            f"One forward factor, up to {q} groups per window, one subset rank at a time.",
        )
        gpu.update(gathered_moment=square, column_logs=8 * inputs, sorted_indices=8 * inputs,
                   summaries=4 * 8 * groups)
        if device == "cuda":
            host.update(sorted_indices=gpu["sorted_indices"], summaries=gpu["summaries"])
        block = h * h * size
        gpu_unit = {
            "window_factors": block, "conditional": block,
            "subset_matrices": block, "subset_factors": block,
            # Window and subset positions, local group IDs and coordinates.
            "subset_indices": 8 * (3 + 2 * q + 2 * h),
            "rank_costs": 8 * subsets,
            # Scales, pivots, logs, status and the minimum/runner-up scan.
            "reductions": 8 * (4 * h + 8 + 2 * subsets),
        }
    else:
        assumptions = ("One order, full gathered moment and factor, tiled output rows.",)
        width = min(outputs, rhs_width)
        gpu["gathered_moment"] = square
        gpu_unit = {"gathered_weights": column, "transformed": column}
        if stage == "curve":
            gpu["energies"] = column
            gpu["losses"] = (groups + 1) * size
            if device == "cuda":
                host["losses"] = gpu["losses"]
        else:
            gpu_unit["solution"] = column
            total = sum(outputs * (inputs - b * group_width) * size for b in requested)
            if retention == "stream":
                # The smallest requested deletion count gives the largest fit.
                kept = inputs - requested[0] * group_width if requested else 0
                gpu["fits"] = outputs * kept * size
                if device == "cuda":
                    assumptions += ("One fit on GPU and host, all distinct fits on disk.",)
                    host["fit"] = gpu["fits"]
                else:
                    assumptions += ("One fit in RAM, all distinct fits on disk.",)
                temp += total
            else:
                location = "GPU" if device == "cuda" else "CPU"
                assumptions += (f"All distinct fits stay on {location}.",)
                gpu["fits"] = total

    if extra_bytes_per_unit:
        gpu_unit["tile_scratch"] = extra_bytes_per_unit
    if device == "cpu":
        assumptions += ("CPU buffers only, no separate staging copy.",)
        host.update(resident)
        host.update(gpu)
        host_unit, gpu_unit = gpu_unit, {}
        resident, gpu = {}, {}

    width = _tile_width(width, multiple, policy, resident, gpu, host, temp, gpu_unit, host_unit)
    gpu.update((name, width * amount) for name, amount in gpu_unit.items())
    host.update((name, width * amount) for name, amount in host_unit.items())
    return MemoryPlan(
        stage, inputs, outputs, precision, group_width, width if stage == "moment" else 0,
        0 if stage == "moment" else width, requested, retention, assumptions, policy,
        MappingProxyType(resident), MappingProxyType(gpu), MappingProxyType(host), temp,
    )
