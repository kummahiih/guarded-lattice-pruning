# GPU-01 · Estimate optimizer memory before allocation

[Ordered queue](../README.md#gpu-optimizer) · [GPU contract and tests](README.md) · [Fixtures A–G](../fixtures.md)

**Prerequisite** — GLP-12. Standard library only for code and tests.

## Assignment

Add a pure-Python workspace estimator for one optimizer stage at a time. Take dimensions, precision, group width, activation chunk size, right-hand-side tile width, live model bytes, output retention and explicit workspace reserves. Count simultaneously live inputs, copies, factors, outputs and scratch buffers. Separate host, GPU and temporary storage. Report assumptions, chosen tile sizes and rejection reasons.

Use the [desktop target](README.md#desktop-memory-target) as a configurable example. Distinguish process headroom from device-wide free space. Compare **additional** demand with free bytes minus reserve, and **total** process demand with the configured cap. Avoid double counting resident tensors. No CUDA queries or allocations are required in this task.

## Acceptance checks

- Verify the four FP64 sizes in the desktop table using integer bytes. FP32 uses half the tensor bytes. A 4,096-square FP64 factor takes 128 MiB.
- Test exact fit, a one-byte shortfall, shrinkable tiles, an impossible resident factor, zero available memory, invalid dimensions, repeated budgets and separate policies for retaining or streaming fits.
- Reject a shape that fits as a bare matrix but exceeds the limit with resident allocations and workspace. Show constant activation storage as total row count grows at fixed chunk size. No allocations proportional to the proposed shape.

## Verify and hand off

Add `tests/test_gpu_memory.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_gpu_memory.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the outcome under GPU-01 in the main queue and follow [AGENTS.md](../../../AGENTS.md). Stop after this assignment.
