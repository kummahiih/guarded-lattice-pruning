# GLP-20 · Share numerical factors across scores and budgets

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

In the reviewed numerical profile, implement grouped static scores and one complete curve for a supplied order. Reuse the group-block design of GLP-10 and the [proposed triangular evaluation](../05-loss-evaluation.md#a-proposed-triangular-reduction-for-whole-paths). Reverse by whole groups, permute both matrices, accumulate tail energies and preserve original IDs in returned fits. Reconstruct only requested ranks. Keep the direct GLP-19 evaluator available to audit uncertainty.

Bound workspace before factorization. Document time, memory, factor counts and what is currently tested. The proposed triangular path needs differential evidence and remains outside any Python verification claim.

## Acceptance checks

- Compare every rank with direct GLP-19 refits on the exact fixtures, multiple outputs and noncontiguous groups. Check both endpoints, zero columns, a nontrivial permutation and explicitly damped inputs.
- Check well-conditioned errors against the GLP-19 tolerances. Exercise pivot failure, cancellation, inadequate memory cap, close scores and deterministic handling of numerical uncertainty.
- Instrument the well-conditioned path to verify a single full factor per static score pass and a single full factor per distinct order, with no dense inverse or per-prefix reconstruction. Do not equate fewer calls with measured speedup.

## Verify and hand off

Use the reviewed numerical profile. Run the standard-library suite separately. Add `tests_optional/numerical/test_fp64_curves.py`.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/numerical -p 'test_fp64_curves.py' -v
```

Record the actual outcome under GLP-20 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
