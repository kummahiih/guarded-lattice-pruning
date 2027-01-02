# Beyond the reference MVP

[Ordered task queue](README.md) · [Validation results](../results/reference-mvp/README.md) · [Research roadmap](../17-roadmap.md)

Run one assignment per thread with **“Implement the next task.”** The first unchecked entry in the ordered queue selects the work. This page explains the sequence. Completion is recorded only in the queue.

## Optional GPU work after GLP-12

Use **“Implement the next GPU task.”** for the [GPU sequence](README.md#gpu-optimizer). This selects one assignment without advancing the GLP entries. The [PyTorch plan](gpu/README.md) targets the dense optimizer work. Keep the CPU guard scans and the exact implementation available for comparison. Reuse reviewed profiles and the numerical contracts from GLP-19 through GLP-21 as they become available. A CPU test of tensor logic leaves CUDA performance unmeasured.

## Optional Ajax work after GLP-16, GLP-17 and GPU-07

Use **“Implement the next Ajax task.”** for the [Ajax sequence](README.md#ajax-9b). The [Ajax plan](ajax/README.md) moves from generated fixtures to a single real block, stock model reload and a comparison with quantization alone. Record each result in the main queue. A desktop result on a particular revision covers only the work it exercised.

## Why this order

The [archived MNIST replay](../results/reference-mvp/diagnostics/logs/mnist.log) found four improved lattice masks and no safe nested departure from static. Greedy as the challenger yielded 19 accepted changes, including one held-out regression. [Fixture E](fixtures.md#e--a-budget-where-the-lattice-beats-greedy) reverses the relative advantage at adjacent budgets. Compare both raw orders and each guarded path.

The [reference profile](../results/reference-mvp/diagnostics/logs/measure.log) found 27 full refits and 255 determinant evaluations at eight groups with one requested fit. The guard scan was inexpensive. Retain the exhaustive generator for small problems and remove repeated refitting before increasing the scope of the experiments.

## Milestones and prerequisites

| Range | Result | Inputs and evidence |
|---|---|---|
| GLP-08–11 | Recomputed greedy, reverse elimination, shared static scores and planner integration | Standard library, exact fixtures, unchanged direct oracles and operation counts |
| GLP-12–15 | Externally supplied orders, streaming calibration, bounded local windows and a matched report | Local deterministic tests and a separate small CPU comparison |
| GLP-16–17 | Artifact checks, legal model widths and retrieval metrics | Temporary local files and hand-computable examples |
| GLP-18–21 | Reviewed CPU numerical environment, FP64 solves and guarded comparisons | Explicit profile review before optional execution, exact differential tests and numerical diagnostics |
| GLP-22–23 | Reviewed stock model stack and physical BERT export | Approved local framework environment, no pretrained weights |
| GLP-24–25 | Frozen MiniLM protocol followed by an authorized offline trial | Reviewed pinned inputs, model and data rights, separate calibration and final measurements |

Keep the earlier reference results pinned to their original revision. The archived scaling script asserts historical refit counts and is deliberately unsuitable as a regression test for the optimized planner. Preserve that evidence and record new measurements separately.

## Boundaries of the evidence

- The [guard pattern replay](../results/reference-mvp/diagnostics/logs/patterns.log) checked 7,199 patterns. The projection checks covered 348 masks across seven fixed cases. The roadmap's broader seeded reference target remains separate.
- A local conditional window can preserve exact costs within its restricted family while missing a global stage. Check every guard on the full declared layer objective.
- A completed profile assessment may identify a hold. Resolve it before executing the affected backend. A test manifest or a candidate revision listed in the design plans does not approve any real artifact.
- A smaller executable test network establishes shape reduction. Pretrained quality, latency and resource savings require the measurements in the later trial.
