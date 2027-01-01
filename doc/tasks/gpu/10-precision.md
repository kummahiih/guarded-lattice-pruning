# GPU-10 · Audit an optional FP32 execution policy

[Ordered queue](../README.md#gpu-optimizer) · [GPU contract and tests](README.md) · [Fixtures A–G](../fixtures.md)

**Prerequisite** — GPU-09. Use an approved PyTorch build. Run the portable tests on CPU and repeat on approved CUDA hardware when available. Report actual device coverage.

## Assignment

Add opt-in FP32 tensor work alongside the FP64 baseline. Keep FP64 as the audit route and do not assume it is faster on a consumer GPU. Make promotion and comparison rules explicit. Disable autocast and TF32 for audited comparisons, restore previous settings even after errors and record the actual computation dtype. Mixed storage and accumulation must be declared separately. Use the same input values across CPU and CUDA.

Carry an independently reliable reference moment or a declared replay mechanism. Merely converting an already rounded FP32 moment to FP64 cannot recover lost information. For ambiguous comparisons, recompute on the original data under the audit policy or abstain. Preserve the same damping. Recheck the exported weight dtype against the similarly stored baseline, then veto and reselect or report a whole-path fallback.

## Acceptance checks

- Compare FP32 with FP64 and exact small fixtures. Inject close scores, tiny pivots, conflicting common masks, nonfinite results, an unavailable high-precision replay and a post-cast regression.
- Check a trustworthy static fallback and a failed baseline that returns no guarded claim. Verify decisions and uncertainty records, without claiming guaranteed floating-point dominance.
- Test restoration of device precision settings and bounded memory during escalation. Report which stages ran on each device and count rechecks. Validate optional storage casts separately from solve accuracy.

## Verify and hand off

Add `tests_optional/torch/test_torch_precision.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/torch -p 'test_torch_precision.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the outcome under GPU-10 in the main queue and follow [AGENTS.md](../../../AGENTS.md). Stop after this assignment.
