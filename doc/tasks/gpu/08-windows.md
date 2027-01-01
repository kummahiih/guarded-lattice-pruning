# GPU-08 · Batch conditional lattice windows

[Ordered queue](../README.md#gpu-optimizer) · [GPU contract and tests](README.md) · [Fixtures A–G](../fixtures.md)

**Prerequisite** — GPU-07. Use an approved PyTorch build. Run the portable tests on CPU and repeat on approved CUDA hardware when available. Report actual device coverage.

## Assignment

Add a restricted challenger to the tensor planner. For disjoint consecutive static windows of at most eight groups, condition on earlier deletions using a forward factor in static order. Scale the conditional moment on both sides by the original column norms. This adds the sum of the log squared norms to a subset log determinant. Batch same-size principal submatrices across windows by subset cardinality. Compute log determinants with checked factorizations in bounded tiles. Reduce to rank minima and recover the small hulls with original-ID ties. Do not copy every subset matrix to the host.

Use [the conditional-window definition](../../04-filtration-candidates.md#preserve-the-original-geometry-locally). Earlier deletions determine the proposal geometry. Later surviving coordinates determine the refitted loss. Reuse GLP-14 where available as an oracle. Resolve genuine ties by original group ID. Use the static order for each failed or unresolved window and record the reason. Score the final order on the original full moment and never label these stages globally canonical.

## Acceptance checks

- Compare every small conditional determinant to the full determinant ratio using A, C and both G cases. Match the exact single-window order for unambiguous data. Test size one, a short final window, noncontiguous groups, a zero-scale window and invalid sizes.
- Verify common static boundaries, ID tie handling, bounded batch sizes and failed-factor handling. Check operation counts scale with windows times at most 256 subsets per window, with no global enumeration.
- On F use three-group windows and verify both guards as in GPU-07. Report only restricted proposal metadata. Demonstrate that CPU and device staging keep the same objective.

## Verify and hand off

Add `tests_optional/torch/test_torch_windows.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/torch -p 'test_torch_windows.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the outcome under GPU-08 in the main queue and follow [AGENTS.md](../../../AGENTS.md). Stop after this assignment.
