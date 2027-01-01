# GPU-04 · Refit one mask on the selected device

[Ordered queue](../README.md#gpu-optimizer) · [GPU contract and tests](README.md) · [Fixtures A–G](../fixtures.md)

**Prerequisite** — GPU-03. Use an approved PyTorch build. Run the portable tests on CPU and repeat on approved CUDA hardware when available. Report actual device coverage.

## Assignment

Implement a direct tensor refit with the [fixed-bias objective](../../03-published-algorithms.md#fixed-bias-reconstruction-objective). Keep the original retained ID order. Validate the full symmetric positive-definite moment and use Cholesky and triangular solves with tiled output columns as needed. Check factor status before consuming it. Preserve raw H₀ and report the optimized loss on H₀ + ηI separately from raw error. Keep η explicit, finite and nonnegative.

Use the existing exact `refit` as a small oracle. Do not compute a dense inverse. Record symmetry, pivot and scaled solve residual checks. A small residual alone cannot certify a poorly conditioned solve.

## Acceptance checks

- Compare all deletion masks on A, B and both signs of C, plus E, zero columns, a multi-output example and a tiny positive pivot. Include empty and full deletion. On well-conditioned FP64 fixtures use relative tolerance 1e−9 plus absolute 1e−11.
- Independently recompute the padded residual objective. Check damped loss equals raw loss plus η times the squared residual-weight norm. Confirm fixed biases and input preservation.
- Test asymmetry, singularity, an indefinite full matrix with an SPD retained submatrix, nonfinite data and a failed factor. Escalate or abstain on unreliable systems. No automatic jitter.

## Verify and hand off

Add `tests_optional/torch/test_torch_refit.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/torch -p 'test_torch_refit.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the outcome under GPU-04 in the main queue and follow [AGENTS.md](../../../AGENTS.md). Stop after this assignment.
