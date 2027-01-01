# GLP-08 · Recompute greedy sensitivity

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Add an exact `greedy_order(W, H, groups)` comparator returning the deletion order and all prefix losses. Begin with the empty set and zero loss. At each step, score every unused group added to the current mask with the existing direct `refit` on the **original** inputs. Minimize total loss, breaking ties by original group ID. Retain the winning loss. Preserve existing planner defaults.

Use [the published definitions](../03-published-algorithms.md) and fixtures A, C and E. This intentionally simple comparator is a reference for later optimizations. Keep its cost visible.

## Acceptance checks

- Check each chosen extension against an independently enumerated table of remaining choices and compare the full curve with direct refits. Check the full order, including the final deletion.
- Reproduce A, both signs of C and the exact E curve. Greedy wins at rank two in E and loses to the lattice at rank three.
- Test identity ties, noncontiguous groups, a zero column and an invalid partition. Confirm input preservation.
- Feed the resulting order and losses into both existing guards against static. Verify nesting, allowed masks and no increase over static at every rank. Do not combine three families in one call.

## Verify and hand off

Use standard-library tests. Run the full suite after the focused check. Add `tests/test_greedy.py`.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_greedy.py' -v
```

Record the actual outcome under GLP-08 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
