# GLP-09 · Score an order with reverse elimination

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Add an exact `sweep_losses(W, H, groups, order)` using [Algorithm 3](../03-published-algorithms.md#algorithm-3--reverse-elimination). Preserve the direct `loss_curve` as an independent oracle. Do not switch planner behavior yet.

Expand the group permutation to original coordinates. Permute H and the weight Gram consistently. Descend through the coordinates. At each whole-group boundary record the entrywise inner product of the leading residual moment and matching weight Gram **before** eliminating the next pivot. Update the residual by the Schur complement. Validate all pivots, including the final one. Keep the existing positive-definite restriction and exact arithmetic.

## Acceptance checks

- Compare every rank, including zero and complete deletion, with the direct curve for all six A orders and all 24 orders of each sign of C. Add E and a multiple-output case.
- For C groups ((0,2),(1,3)), test both orders. The one-group losses in label order are (2,16) for C− and (6,16) for C+. Full losses are 18 and 22.
- Reject invalid permutations, inexact inputs, asymmetry and nonpositive pivots. Check that inputs are unchanged.
- Instrument the actual call sites. One descending elimination must produce the whole curve with zero coefficient refits. Document operation and storage costs. Keep timing out of assertions.

## Verify and hand off

Use standard-library tests. Run the full suite after the focused check. Add `tests/test_reverse_sweep.py`.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_reverse_sweep.py' -v
```

Record the actual outcome under GLP-09 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
