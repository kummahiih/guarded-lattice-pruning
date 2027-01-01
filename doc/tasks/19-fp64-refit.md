# GLP-19 · Calibrate and refit one layer in FP64

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Use the reviewed CPU numerical environment from GLP-18. Keep optional imports isolated. Implement a chunked FP64 uncentered moment and a direct fixed-bias refit for a single deletion mask. Retain the raw moment, apply only explicit nonnegative raw-coordinate damping and report both raw and optimized losses. Solve the retained normal equations without an explicit inverse. Preserve the reference integer/Fraction interface.

Record rank policy, finite checks, symmetry and solve residual diagnostics. For unreliable inputs abstain explicitly or use a documented stable projection against the design if available. See [the numerical safeguards](../10-experiments.md#when-comparisons-are-close).

## Acceptance checks

- Compare all masks of A, C and E and grouped B to exact retained IDs, coefficients and losses. On well-conditioned cases target relative tolerance 1e−9 plus absolute 1e−11. Report the maximum observed errors.
- Check chunk partition invariance on D and E. Compare damped solutions with exact refits on H₀ + ηI and verify raw loss plus η times the squared residual-weight norm.
- Test zero and full deletion, a zero regressor, singular and nearly dependent designs, nonfinite input and unsupported rank. No silent jitter. Demonstrate that the original suite still runs without importing the backend.

## Verify and hand off

Use the reviewed numerical profile. Run the standard-library suite separately. Add `tests_optional/numerical/test_fp64_refit.py`.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/numerical -p 'test_fp64_refit.py' -v
```

Record the actual outcome under GLP-19 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
