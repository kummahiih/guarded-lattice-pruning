"""Schedule paired rounds and summarize externally measured GLP-24 traces."""

from math import fsum, isfinite
from random import Random
from statistics import median, quantiles
from typing import NamedTuple

from .minilm_preflight import Measurement, _MAX_RSS


class TimingRun(NamedTuple):
    """One fresh process, with synchronized latency seconds after warm-up."""

    cold_seconds: float
    latencies: tuple[float, ...]
    peak_rss_bytes: int


class TimingSummary(NamedTuple):
    cold_seconds: float
    p50_seconds: float
    p95_seconds: float
    throughput: float
    peak_rss_bytes: int
    paired_deltas: tuple[float, ...]


def _check_settings(measurement):
    if type(measurement) is not Measurement or any(
        type(a) is not type(b) or a != b for a, b in zip(measurement, Measurement(), strict=True)
    ):
        raise ValueError("expected the frozen GLP-24 measurement settings")


def paired_order(conditions, measurement=Measurement()):
    """Shuffle each round from the same ordered set of (arm, width) keys."""
    _check_settings(measurement)
    if not isinstance(conditions, tuple) or not conditions or any(
        not isinstance(key, tuple) or len(key) != 2 or not isinstance(key[0], str)
        or not key[0] or type(key[1]) is not int or key[1] <= 0 for key in conditions
    ):
        raise ValueError("expected a tuple of (arm, width) keys")
    if len(set(conditions)) != len(conditions):
        raise ValueError("duplicate timing condition")
    rng = Random(measurement.order_seed)
    rounds = []
    for _ in range(measurement.processes):
        order = list(conditions)
        rng.shuffle(order)
        rounds.append(tuple(order))
    return tuple(rounds)


def _checked_runs(runs, measurement):
    runs = tuple(runs)
    if len(runs) != measurement.processes:
        raise ValueError("incomplete timing rounds")
    for run in runs:
        if (not isinstance(run, TimingRun) or not isinstance(run.latencies, tuple)
                or len(run.latencies) != measurement.repetitions):
            raise ValueError("incomplete timing trace")
        if type(run.peak_rss_bytes) is not int or not 0 < run.peak_rss_bytes <= _MAX_RSS:
            raise ValueError("invalid or excessive peak RSS")
        times = (run.cold_seconds, *run.latencies)
        if (any(type(t) not in (int, float) or not 0 < t <= measurement.timeout_seconds
                for t in times) or fsum(times) > measurement.timeout_seconds):
            raise ValueError("invalid duration or process timeout")
    return runs


def summarize_timing(runs, measurement=Measurement(), *, original=None) -> TimingSummary:
    """Pool warm timings for inclusive percentiles and examples per second.

    Report the median cold load separately. Pair process medians by round,
    retaining condition minus original in seconds, including regressions.
    """
    _check_settings(measurement)
    runs = _checked_runs(runs, measurement)
    deltas = ()
    if original is not None:
        baseline = _checked_runs(original, measurement)
        deltas = tuple(median(a.latencies) - median(b.latencies)
                       for a, b in zip(runs, baseline, strict=True))
    values = tuple(t for run in runs for t in run.latencies)
    throughput = len(values) * measurement.batch_size / fsum(values)
    if not isfinite(throughput):
        raise ValueError("nonfinite throughput")
    return TimingSummary(
        median(run.cold_seconds for run in runs), median(values),
        quantiles(values, n=100, method="inclusive")[94], throughput,
        max(run.peak_rss_bytes for run in runs), deltas,
    )
