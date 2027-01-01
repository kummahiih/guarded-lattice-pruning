"""Bounded CPU profile for the fixed comparisons. No timings in unit tests."""

import cProfile
import platform
from functools import partial
from statistics import median
from timeit import repeat

import guarded_lattice_pruning as glp
from guarded_lattice_pruning.filtration import _scaled_determinant

from .reference_comparison import (
    CHALLENGERS, MATRIX_WINDOW, SIZES, compare, direct_static, matrix_case, prepare,
)
from .reference_networks import NETWORKS, network_cases, network_results


def counts(run):
    """Count by code object across all import sites, separately from timing."""
    profiler = cProfile.Profile()
    profiler.runcall(run)
    calls = {entry.code: entry.callcount for entry in profiler.getstats()}
    functions = glp.refit, glp.sweep_losses, glp.exact_flag, _scaled_determinant
    return tuple(calls.get(fn.__code__, 0) for fn in functions)


def timing(run, number=1, scale=1000):
    samples = [elapsed * scale / number for elapsed in repeat(run, repeat=3, number=number)]
    return " ".join(f"{x:.3f}" for x in (median(samples), min(samples), max(samples)))


def main():
    # Complete every parity check before emitting any timing.
    cases = []
    for d, n in SIZES:
        inputs, budgets = matrix_case(d, n), (n // 2,)
        record = compare(inputs, budgets, MATRIX_WINDOW)
        cases.append((inputs, budgets, record))
    for record in network_results():
        print(record["network"], record["method"], "MSE", record["mse"])
    print(platform.python_implementation(), platform.python_version(),
          platform.system(), platform.release(), platform.machine())
    print("Preparation ms (median min max), then refits sweeps flags determinants")
    for inputs, budgets, record in cases:
        print("width/groups", len(inputs[1]), len(inputs[2]), "requested", budgets,
              "realized", record["realized"], "retained", record["retained_widths"],
              "global fallback", record["global"].get("static_fallback"))
        runs = {"direct": partial(direct_static, inputs, budgets)}
        for method in ("shared", *CHALLENGERS):
            runs[method] = partial(prepare, inputs, budgets, method, MATRIX_WINDOW)
        for method, run in runs.items():
            calls = counts(run)  # Also warms up the exact workload.
            print(method, timing(run), *calls, flush=True)

    print("Network preparation ms and forward us/row (median min max)")
    for name, method, build in network_cases():
        model, _ = build()
        rows = NETWORKS[name][-1]

        def forward():
            return tuple(model(x) for x in rows)

        forward()
        print(name, method, timing(build, 5), timing(forward, 50, 1_000_000 / len(rows)))


if __name__ == "__main__":
    main()
