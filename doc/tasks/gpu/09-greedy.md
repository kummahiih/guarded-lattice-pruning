# GPU-09 · Vectorize recomputed greedy pruning

[Ordered queue](../README.md#gpu-optimizer) · [GPU contract and tests](README.md) · [Fixtures A–G](../fixtures.md)

**Prerequisite** — GPU-08. Use an approved PyTorch build. Run the portable tests on CPU and repeat on approved CUDA hardware when available. Report actual device coverage.

## Assignment

Add the [greedy comparator](../08-greedy.md) as a separate optional generator. At each step batch joint scores for the remaining groups using the current refitted weights and conditional moment or precision. Retain the sequential dependency between steps. Minimize total loss with original ID tie-breaking. Keep a direct small reference and use checked block updates or fresh factorizations when needed. See [the update costs](../../07-complexity.md#work-and-memory-by-operation).

Record update drift, rebase or stop on a bad pivot, and handle memory admission for any dense precision retained by this variant. Re-score the finished order on the original data using GPU-06 before any guard call. Bound the number of greedy steps or problem size for expensive comparisons. Never present a truncated prefix as a complete candidate.

## Acceptance checks

- Match every exact extension choice and the all-rank curve on A, both C signs, E, a multi-output case and noncontiguous groups. E must give 10 at rank two and 335/16 at rank three.
- Check zero columns, a true tie, an uncertain near-tie, a forced rebase and an over-budget request. Verify the original inputs survive.
- Count one sequential decision per deleted group and batched work across remaining candidates. Avoid one device synchronization per alternative. Test raw greedy and static guarded with greedy separately.

## Verify and hand off

Add `tests_optional/torch/test_torch_greedy.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/torch -p 'test_torch_greedy.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the outcome under GPU-09 in the main queue and follow [AGENTS.md](../../../AGENTS.md). Stop after this assignment.
