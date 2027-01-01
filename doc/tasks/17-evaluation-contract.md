# GLP-17 · Plan matched budgets and retrieval metrics

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Implement small standard-library helpers for the [seven-budget evaluation](../10-experiments.md#matched-comparisons-and-data). Given a width, valid group sizes and alignment, choose the nearest legal positive retained width for each requested deletion fraction. Preserve at least one group, require actual compression and prefer greater retention on ties. Use exact arithmetic for rounding. Coalesce identical physical widths while preserving all requested fractions. Account separately for the original model.

Add deterministic retrieval scoring from supplied ranked IDs and judgments. Define nDCG@10, recall@10, treatment of unjudged and zero-relevant queries, duplicates, tie ordering and query averaging. Keep these metrics separate from layer losses.

## Acceptance checks

- On width 1,536, singleton groups and alignment eight, the 10/20/30/40/50/60/75 percent requests retain 1,384 / 1,232 / 1,072 / 920 / 768 / 616 / 384 channels respectively. Test half-way ties, stricter grouping, duplicate targets and no legal reduction.
- Check perfect, reversed and truncated rankings, equal scores, invalid duplicates and empty relevance. With one relevant document at rank two expect recall 1 and nDCG 1/log₂(3).
- Confirm one report row per realized width, requested-to-realized mapping, and that evaluation never feeds judgments to the planner.

## Verify and hand off

Use standard-library tests. Run the full suite after the focused check. Add `tests/test_evaluation_contract.py`.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_evaluation_contract.py' -v
```

Record the actual outcome under GLP-17 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
