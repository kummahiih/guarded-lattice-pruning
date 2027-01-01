# GLP-01 · Select safe segments

[Queue and test command](README.md) · [Fixture A](fixtures.md) · [Algorithm 2](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/03-published-algorithms.md)

## Prompt

Implement Algorithm 2 in `src/guarded_lattice_pruning/guards.py`. Create the minimal package initializer and `tests/test_segment_guard.py`. Deliver a useful operation in this first change. No packaging or numerical backend is needed.

Expose `segment_guard(baseline, candidate, baseline_losses, candidate_losses)` returning a tuple of deleted labels in order. Each input order must be a permutation of the same labels from 0 through n−1. Require both loss lists to have exactly n+1 nonnegative exact values, starting at zero. Reject conflicting losses for identical deleted sets.

Find every rank at which the two prefix **sets** agree. For each interval between consecutive cuts, take the candidate slice if it wins or ties at every interior rank. Otherwise keep the baseline slice. Concatenate the slices. Weights and matrices are outside this task.

## Acceptance tests

- Fixture A returns (0, 2, 1). The rank-two win cannot rescue the losing segment.
- With baseline (0, 1, 2, 3), candidate (1, 0, 3, 2) and losses (0, 2, 4, 6, 8) and (0, 1, 4, 7, 8), return (1, 0, 2, 3). The sets at rank two are equal despite different order.
- Ties throughout select the candidate. Empty and one-label inputs work. A distinct-mask tie must be tested separately from an identical mask.
- Duplicate or mismatched labels, wrong curve length, missing endpoints and inconsistent common-mask values raise a clear error.

Run the focused file and full suite. Record completion in the [queue](README.md) only if both pass. Stop after GLP-01.
