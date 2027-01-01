# GPU-05 · Batch static group sensitivity solves

[Ordered queue](../README.md#gpu-optimizer) · [GPU contract and tests](README.md) · [Fixtures A–G](../fixtures.md)

**Prerequisite** — GPU-04. Use an approved PyTorch build. Run the portable tests on CPU and repeat on approved CUDA hardware when available. Report actual device coverage.

## Assignment

Port [shared group scoring](../10-shared-scores.md) to tensor operations. Factor H = LLᵀ once. For a tile of groups, build only the corresponding identity columns, solve LZ = I[:, tile] and split Z by group. For group J, form P_JJ = Z_Jᵀ Z_J and evaluate tr(W_J P_JJ⁻¹ W_Jᵀ) through a block solve. Apply the singleton shortcut only when valid. Keep equal-width groups intact, including noncontiguous coordinates.

Use batched matrix products and solves. Transfer a compact score vector once if sorting on CPU. Keep original IDs as the secondary key. Handle uncertain orderings explicitly. Peak workspace must scale with the chosen tile rather than the number of groups times a full matrix.

## Acceptance checks

- Match the exact label-indexed scores and static orders on A–F where applicable, including ties and zero columns. Confirm B's joint score of 6 versus scalar sum 3. Check C with singletons and with the noncontiguous pairs `((2,0),(3,1))`.
- Compare tiles of one, several groups and a short final tile. Check a multi-output case and label permutations. Verify one factorization of the full moment, bounded batched right-hand sides and no full refit per group.
- Reject failed or nonfinite block solves. Record any high-precision recheck. Confirm there is no per-label device scalar read or dense inverse allocation.

## Verify and hand off

Add `tests_optional/torch/test_torch_scores.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/torch -p 'test_torch_scores.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the outcome under GPU-05 in the main queue and follow [AGENTS.md](../../../AGENTS.md). Stop after this assignment.
