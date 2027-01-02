# AJAX-02 · Narrow a synthetic Qwen-style gated MLP

[Ordered queue](../README.md#ajax-9b) · [Ajax contract](README.md) · [Tests and handoff](README.md#tests-and-handoff)

**Prerequisites** — AJAX-01. Use generated tensors in the applicable PyTorch environment.

## Assignment

Implement a small tensor-only operation using [the existing refit](../../../src/guarded_lattice_pruning/torch_backend.py). For a bias-free gated block form `z = SiLU(gate(x)) * up(x)`. Calibrate on valid rows of z, the input to the down projection. Use a supplied retained set for this task. Keep the corresponding gate and up rows in original order and reconstruct the down weights on those same IDs. Return the three physical tensors, retained IDs and fit diagnostics so later tasks can reuse the result.

Use generated FP64 matrices. Keep the residual width, token ordering and input tensors intact. Exercise the operation in a tiny residual block without importing Transformers. Keep the existing BERT implementation unchanged.

## Acceptance checks

- For hidden width 4 and expansion 8, keep IDs `(0, 3, 5, 7)`. Verify all three compact shapes, the reduction from 96 to 48 weights and the original residual shape.
- With a full-rank fixture compare compact outputs on fresh rows against a full-width block with the **refitted** down weights padded with zeros. Separately report deviation from the original teacher. Check no deletion, masks and noncontiguous inputs.
- Detect mismatched producer IDs, repeated or out-of-range indices, an empty retained set, unsupported shapes and caller mutation. Use the same device assertions as GPU-03.

## Verify and hand off

Add `tests_optional/torch/test_ajax_mlp.py` and run the focused check.

```sh
GLP_TEST_DEVICE=cpu PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/torch -p 'test_ajax_mlp.py' -v
```

Repeat with `GLP_TEST_DEVICE=cuda:0` on the designated desktop. Run the [applicable full suites](README.md#tests-and-handoff). Follow [AGENTS.md](../../../AGENTS.md), record evidence under AJAX-02 and stop after this assignment.
