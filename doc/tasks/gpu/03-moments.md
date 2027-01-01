# GPU-03 · Stream calibration into a tensor moment

[Ordered queue](../README.md#gpu-optimizer) · [GPU contract and tests](README.md) · [Fixtures A–G](../fixtures.md)

**Prerequisite** — GPU-02. Use an approved PyTorch build. Run the portable tests on CPU and repeat on approved CUDA hardware when available. Report actual device coverage.

## Assignment

Create the optional tensor entry point and explicit execution policy. Start with FP64 on CPU or a named CUDA device. Keep the public exact import independent of torch. Under inference mode, consume one-shot activation batches, select valid rows before accumulation and compute the uncentered sum with matrix products such as `addmm_`. Divide by the total valid row count once. Preserve the raw moment and identify any requested damping separately.

Use the budget check before allocating. Account for input conversion and device transfers. Do not retain all activations, gradients or a tensor per token. This component takes supplied activations and needs no model loader.

## Acceptance checks

- Match the exact D and E moments including the 1/7 and 1/14 scales. Test uneven batches, padding, a fully masked chunk, one-shot iterators and input tensors requiring gradients. Results have no gradient history.
- Reject empty effective input, inconsistent widths, nonfinite valid rows, unsupported precision, device mismatch and a missing explicitly requested device. Check byte-cap rejection before bulk allocation.
- Verify the moment remains on the requested device, the audit records valid rows and dtype, and ordinary package import still succeeds with site packages disabled.

## Verify and hand off

Add `tests_optional/torch/test_torch_moments.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/torch -p 'test_torch_moments.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the outcome under GPU-03 in the main queue and follow [AGENTS.md](../../../AGENTS.md). Stop after this assignment.
