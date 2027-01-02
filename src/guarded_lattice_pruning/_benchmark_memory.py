"""Conservative admission estimate for one isolated GPU-12 layer pair."""

import sys
from typing import NamedTuple

from .gpu_memory import MemoryPolicy, _check_integer, estimate_workspace


_GiB = 1 << 30


class Preflight(NamedTuple):
    gpu_bytes: int
    host_bytes: int
    reasons: tuple[str, ...]


def preflight(width, outputs, *, free_gpu, available_host, gpu_cap=10 << 30, host_cap=20 << 30):
    """Price the largest paired case before allocating any layer tensors.

    All memory arguments are bytes. Include full tiles even if a smaller
    one would fit. A passing estimate cannot reserve the available memory.
    """
    for name, value in (("free_gpu", free_gpu), ("available_host", available_host),
                        ("gpu_cap", gpu_cap), ("host_cap", host_cap)):
        _check_integer(name, value, 0)
    _check_integer("width", width, 1)
    _check_integer("outputs", outputs, 1)
    groups = width // 16
    # Size each stage without letting a low caller cap silently shrink a tile.
    policy = MemoryPolicy(free_gpu_bytes=sys.maxsize, gpu_cap_bytes=sys.maxsize,
                          host_cap_bytes=sys.maxsize)

    def stage(name, **options):
        return estimate_workspace(name, width, outputs, policy=policy, group_width=16,
                                  chunk_rows=256, rhs_width=256, **options).total_gpu_bytes

    square, weights = 8 * width * width, 8 * width * outputs
    ranks = (groups // 4, groups // 2)
    fits = sum(8 * outputs * (width - 16 * rank) for rank in ranks)
    # Use full FP64 workspace even on replay. The raw moment, the shifted
    # metric and FP32 copies of the metric and teacher can all coexist.
    peak = max(stage("moment") + weights, stage("scores"), stage("curve"),
               stage("windows", window_size=2), stage("refit", budgets=ranks))
    working = peak + square + (square + weights) // 2
    # Reserve 512 MiB each for context and solver and 1 GiB for the allocator.
    gpu = working + 2 * _GiB
    # Include source tensors, a staging tile, CPU reference and returned
    # exports, comparison scratch and 2 GiB for the worker and native libraries.
    host = working + square + 2 * weights + 256 * width * 8 + 2 * fits + 2 * _GiB
    checks = (
        ("GPU process cap", gpu, gpu_cap),
        ("GPU free after 1 GiB reserve", gpu, max(0, free_gpu - _GiB)),
        ("host process cap", host, host_cap),
        ("host available after 2 GiB reserve", host, max(0, available_host - 2 * _GiB)),
    )
    reasons = tuple(f"{name} needs {need} bytes, limit {limit}"
                    for name, need, limit in checks if need > limit)
    return Preflight(gpu, host, reasons)
