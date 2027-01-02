"""Unit conversion and aggregation for the optional, paired desktop benchmark."""

import math
from statistics import median
from typing import NamedTuple


STAGES = ("input", "calibration", "scores", "windows", "static_curve", "candidate_curve",
          "guard", "audit", "validation", "exports", "transfers", "return", "preparation")


class Sample(NamedTuple):
    wall_seconds: float
    event_ms: float | None = None
    allocated_bytes: int | None = None
    reserved_bytes: int | None = None


def _positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("missing or invalid timing")
    return value


def _peak(values):
    if None in values:
        return None
    if any(type(x) is not int or x < 0 for x in values):
        raise ValueError("invalid byte count")
    return max(values)


def paired(cpu, cuda):
    """Match by repetition. The first call is cold and never enters a ratio."""
    if len(cpu) != len(cuda) or len(cpu) < 2:
        raise ValueError("need a cold pair and at least one complete warm pair")
    host = [_positive(t.wall_seconds) * 1000 for t in cpu]
    device = [_positive(t.wall_seconds) * 1000 for t in cuda]
    events = [_positive(t.event_ms) for t in cuda]
    warm = (host[1:], device[1:], events[1:])
    n = len(host) - 1
    ratios = [a / b for a, b in zip(*warm[:2], strict=True)]
    return dict(
        warm_pairs=n, cpu_ms=host, cuda_ms=device, event_ms=events,
        median_ms=[median(values) for values in warm],
        p95_ms=([sorted(values)[math.ceil(.95 * n) - 1] for values in warm] if n >= 20 else None),
        cpu_over_cuda=median(ratios),
        allocated_bytes=_peak([t.allocated_bytes for t in cuda]),
        reserved_bytes=_peak([t.reserved_bytes for t in cuda]),
    )


def summarize(rows):
    """Exclude failures and admission decisions from all device comparisons."""
    totals = dict(cpu=0, cuda=0, tied=0, failed=0, declined=0)
    for row in rows:
        status = row["status"]
        if status == "measured":
            ratio = _positive(row["cpu_over_cuda"])
            key = "cuda" if ratio > 1 else "cpu" if ratio < 1 else "tied"
            totals[key] += 1
        elif status in ("failed", "declined"):
            totals[status] += 1
        else:
            raise ValueError("unknown case status")
    return totals


def time_gate(width, seconds_4096, remaining):
    """Require a completed 4096 sweep before admitting larger layers."""
    if remaining <= 0:
        return "wall budget exhausted"
    if width > 4096:
        if seconds_4096 is None:
            return "no complete 4096 timing for projection"
        estimate = 1.5 * _positive(seconds_4096) * (width / 4096) ** 3
        if estimate > remaining:
            return f"projected {estimate:.1f} s exceeds {remaining:.1f} s left"
    return None
