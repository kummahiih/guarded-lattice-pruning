# GPU-07 · Connect the tensor optimizer to guarded selection

[Ordered queue](../README.md#gpu-optimizer) · [GPU contract and tests](README.md) · [Fixtures A–G](../fixtures.md)

**Prerequisite** — GPU-06. Use an approved PyTorch build. Run the portable tests on CPU and repeat on approved CUDA hardware when available. Report actual device coverage.

## Assignment

Expose one optional tensor `plan` entry point accepting W, H, group partition, deletion budgets, device, memory and numerical policies, static-only mode or one supplied challenger and either existing guard. Keep the exact API unchanged. Batch-copy only compact orders, losses and diagnostics to the CPU. Reuse the guard scans on validated comparison flags, extracting an internal decision helper if needed. The public exact guards must still reject floats. Never use a tolerance as a transitive ordering.

Score each distinct order once, share losses for identical masks, and [recheck close comparisons](../../10-experiments.md#when-comparisons-are-close). Veto unresolved choices and rerun selection or return the validated static path. Reconstruct only distinct requested exports. For p surviving columns, solve `V L[:p,:p] = Y[:,:p]` on the right when the source factor is available, then restore original ID order. A selected path can switch source orders. Use the correct source at each rank or a direct fit from original W and H. Check actual stored coefficients and baseline after any cast.

Document a minimal CPU example and the equivalent explicit CUDA call. Include an optional stage breakdown to expose time spent in Python, tensor operations and transfers. Synchronize device timings only in profiling mode. Keep outputs, fallback reasons, device placement and numerical status auditable.

## Acceptance checks

- Confirm parity on A–F for all reliable choices. F must give 38/9 with two-pass and 23 with segment at rank two. Compare fits after switches with direct originals, including a nontrivial retained permutation.
- Exercise identical orders, shared masks, repeated and unsorted budgets, no exports, distinct ties, failed challenger, unreliable baseline and a cast reversing a gain. No silent CPU fallback.
- Verify at most two complete scoring sweeps and one normal output reconstruction per unique requested mask. Count validation refits separately. Ensure sparse exports still guard all ranks and both exact guards retain their original contract.

## Verify and hand off

Add `tests_optional/torch/test_torch_plan.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/torch -p 'test_torch_plan.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the outcome under GPU-07 in the main queue and follow [AGENTS.md](../../../AGENTS.md). Stop after this assignment.
