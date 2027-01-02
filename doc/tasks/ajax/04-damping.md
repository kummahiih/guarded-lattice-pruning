# AJAX-04 · Handle rank-deficient calibration explicitly

[Ordered queue](../README.md#ajax-9b) · [Ajax contract](README.md) · [Tests and handoff](README.md#tests-and-handoff)

**Prerequisites** — AJAX-03. Use generated tensors in the applicable PyTorch environment.

## Assignment

Add an opt-in numerical path for a positive semidefinite moment H₀ from valid streamed outer products. The present planner and refit require a reliable positive-definite raw moment even with damping. Preserve strict defaults and the exact API. For the new path require trustworthy calibration provenance or a checked PSD criterion. A successful shifted factorization alone cannot validate arbitrary raw input.

Use Hη = H₀ + ηI with a declared finite positive η. Apply the shift once throughout static scoring, conditional proposals, complete curves, comparisons, vetoes and reconstruction. Reuse existing SPD operations where possible. Record the original scale, shift, checks and any abstention. For residual weight matrix E against the original teacher, report raw loss and raw loss plus η‖E‖² separately, including after casting. Limit the numerical guard claim to its declared metric.

## Acceptance checks

- For the single activation row `(1, 1)`, weights `(1, 1)`, retained ID 0 and η = 1, require coefficient 3/2, raw loss 1/4 and shifted loss 3/2. Cross-check all masks against a small independent direct reference.
- Compare both guards and scores against the ordinary SPD planner supplied Hη with zero additional damping. Exercise duplicate columns, fewer rows than channels, a tiny unreliable shift, nonfinite values, invalid η and an indefinite raw input made positive definite by shifting.
- Verify that the strict path still rejects a singular raw matrix. If the FP32 policy is supported here, check a forced FP64 replay with the same shift. Otherwise reject that combination explicitly. Check raw input preservation, device placement, shift memory accounting and post-cast regression handling.

## Verify and hand off

Add `tests_optional/torch/test_ajax_damping.py` and run the focused check.

```sh
GLP_TEST_DEVICE=cpu PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/torch -p 'test_ajax_damping.py' -v
```

Repeat with `GLP_TEST_DEVICE=cuda:0` on the designated desktop. Run the [applicable full suites](README.md#tests-and-handoff). Follow [AGENTS.md](../../../AGENTS.md), record evidence under AJAX-04 and stop after this assignment.
