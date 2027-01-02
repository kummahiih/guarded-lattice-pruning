# PyTorch acceleration for the pruning optimizer

[Task queue](../README.md#gpu-optimizer) · [Exact fixtures](../fixtures.md) · [Numerical policy](../../10-experiments.md#when-comparisons-are-close) · [Operation counts](../../07-complexity.md)

**Goal** — measure whether a GPU reduces the time and memory needed to choose channels and refit weights at the same numerical quality. The optimizer prepares weights offline before inference. It requires no gradient updates, training framework or pretrained model download.

In a thread on this repository, say **“Implement the next GPU task.”** In an unbound thread, use the following prompt.

```text
Implement the next GPU task in kummahiih/guarded-lattice-pruning.
Read AGENTS.md first. Complete one unchecked GPU task and its tests, then stop.
```

All checkboxes live in the [ordered task queue](../README.md#gpu-optimizer). GPU work can start after GLP-12. The ordinary task prompt keeps its existing priority. Use one thread at a time and base the next thread on the integrated change. A missing CUDA device does not prevent work on the ordinary GLP assignments.

## What runs where

| Stage | Intended execution | Evidence |
|---|---|---|
| Memory estimates, input checks, group IDs and budgets | Standard-library Python | Predict required storage before allocating |
| Uncentered moments, precision blocks, full loss curves and requested fits | Optional PyTorch tensor operations on CPU or CUDA | Compare with exact refits and check actual device placement |
| Conditional windows and recomputed greedy | Batched tensor math, bounded candidate sets | Measure both proposal time and final guarded quality |
| Segment and two-pass selection | CPU over compact order and comparison data | Check feasibility at every rank and avoid per-rank host transfers |
| Desktop evaluation | Same problem in PyTorch on CPU and CUDA | Compare complete optimization time, numerical drift and memory peaks |

The [reference profile](../../results/reference-mvp/README.md#profiling-a-single-midpoint-budget) motivated moving the dense work into tensor operations. GLP-10 and GLP-11 have since reduced repeated refits. Benchmark the current implementation alongside an optimized tensor CPU baseline. A comparison against the historical Fraction timings alone cannot isolate the benefit of CUDA.

## Shared contract

- Keep `import guarded_lattice_pruning` and the exact API independent of PyTorch. Declare packages in the root [requirements.txt](../../../requirements.txt) and use an explicit optional module such as `guarded_lattice_pruning.torch_backend`. No custom CUDA, compiler extension, mandatory Transformers import or package installation on import.
- Reuse the [CPU numerical contracts](../19-fp64-refit.md) and [guard policy](../21-numerical-guard.md). Inspect the current branch before adding an operation. Extend what exists and use one numerical decision policy. Do not fork a second optimizer for each device. If a planned CPU component is absent, use the exact oracle on small inputs and keep the tensor operations callable on CPU.
- Use explicit device, dtype and memory policy. An explicit CUDA request must never silently select CPU. An optional automatic mode may route a whole stage to CPU if it records why, where the tensors moved and what it cost. Keep all large tensors on one device within a stage. Bound temporary storage and release layer state promptly.
- Start with FP64 and no autograd. No ambient autocast, implicit downcasting, silent regularization or persistent changes to global precision settings. Acceleration changes the execution path. A numerical comparison only establishes a result under its recorded policy. Preserve the exact guard API and never describe rounded values converted to fractions as exact model losses.
- Use raw coordinates and the same original teacher, post-activation inputs, valid rows, groups, fixed bias and damping for both orders. Treat zero-weight columns as possible regressors. On nonfinite inputs, a failed factor or an unreliable baseline, report failure. If only a challenger fails, disclose the fallback and retain the validated static path.
- Avoid Python loops over scalar matrix entries or masks on the device. Batch matrix work and transfers. In particular avoid reading a CUDA scalar inside a loop with `.item()`, `bool(tensor)` or repeated CPU copies. A factorization status check at a defined boundary is appropriate. Keep profiling and synchronization outside the hot path unless correctness requires them.

Use the [FP64 refit checks](04-refit.md#acceptance-checks) on well-conditioned fixtures. Compare integer IDs and masks exactly when the decision is reliable. Record unstable ties, failed solves and any rechecks. Keep test tolerances separate from the [guard decision policy](../../10-experiments.md#when-comparisons-are-close).

## Desktop memory target

Use a configurable 12 GiB GPU profile such as the RTX 4070 Ti. Proposed working limits are **10 GiB of process GPU memory, 20 GiB of host RAM and 100 GiB of temporary disk**. These are engineering targets. Query available memory at execution time, reserve headroom for the desktop and solver workspace, and lower the effective limit as needed. A configured cap does not reserve memory or guarantee allocation.

For a 12,288-input, 4,096-output layer in FP64, the following are estimates based on tensor sizes.

| Live tensor | Size |
|---|---:|
| One square moment or Cholesky factor | 1,152 MiB |
| One consumer weight matrix or transformed copy | 384 MiB |
| One chunk of 256 activation rows | 24 MiB |
| Three square matrices and two weight-sized matrices | 4,224 MiB |

Include output fits, gathered copies, tile buffers, model residency, CUDA context, allocator and solver workspace separately. Never reserve a full square per group or keep all requested fits live without accounting for them. Process one layer at a time. If an estimate fails, shrink the relevant tile, stream requested outputs, choose an explicitly allowed CPU route or decline that shape. Small tiles cannot fix an oversized resident factor.

## Tests and handoff

Every task runs the [complete standard-library suite](../README.md#running-the-tests) in addition to its focused command. GPU-01 and GPU-02 use standard-library tests. GPU-03 through GPU-10 use the reviewed PyTorch build on CPU for portable checks. A CPU pass validates tensor logic only. When CUDA is available in the reviewed environment, also exercise the same cases there. GPU-11 and GPU-12 require real CUDA evidence. Use the same reviewed build for the CPU and GPU sides of the comparison.

Run the applicable suites from the repository root. Set `GLP_TEST_DEVICE` explicitly because the portable PyTorch tests default to CPU. On the CUDA desktop run the same fixtures on both devices, then check actual CUDA execution.

```sh
GLP_TEST_DEVICE=cuda:0 PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/torch -p 'test_*.py' -v
GLP_TEST_DEVICE=cpu PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/torch -p 'test_*.py' -v
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/cuda -p 'test_*.py' -v
```

The CUDA suite must signal a missing device clearly when requested. A skip, mock or CPU fallback cannot complete a hardware task. Keep tests small, offline and deterministic. Keep full timings outside discovery. Record actual test counts and device coverage under the completed ID in the main queue. Commit no local paths, private device identifiers, model inputs or credentials.

## References for implementation

- [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html) covers synchronization, timing, precision control and the caching allocator.
- [Numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) covers differences across platforms and ill-conditioned linear algebra.
- [Triangular solves](https://docs.pytorch.org/docs/stable/generated/torch.linalg.solve_triangular.html) support batches. The [experimental Cholesky interface](https://docs.pytorch.org/docs/stable/generated/torch.linalg.cholesky_ex.html) returns status information that callers must check.
- [Free device memory](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.mem_get_info.html) is a snapshot for the whole device. Compare allocator peaks with independent process-level measurements when available.
- [Scanner review](../../13-scanner-bootstrap.md) and [dependency policy](../../12-dependencies.md) apply to the optional profile. Check the documentation matching the reviewed version before relying on an API.
