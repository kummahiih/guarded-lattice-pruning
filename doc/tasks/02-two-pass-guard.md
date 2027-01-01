# GLP-02 · Find every feasible two-order improvement

[Queue and test command](README.md) · [Fixture A](fixtures.md) · [Algorithm 5](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/03-published-algorithms.md#algorithm-5-and-its-precise-limits)

## Prompt

Extend `guards.py` with `two_pass_guard` using GLP-01's argument order, validation, exact comparisons and return type. Add `tests/test_two_pass_guard.py`. Use inverse positions and running maxima for prefix containment. A path must be safe and nested at every rank. Prefer the candidate when it passes both scans, including ties.

Let M_AB(i) be the largest one-based position in B of any of the first i labels of A, with M_AB(0) = 0. Write S for baseline, F for candidate and g for candidate loss ≤ baseline loss at each rank. Follow the published recurrence.

```text
u[0] = true
u[i] = g[i] and (u[i−1] or M_SF(i−1) ≤ i)        for i = 1 to n
v[n] = true
v[i] = g[i] and (v[i+1] or M_FS(i) ≤ i+1)        for i = n−1 down to 0
```

Choose the F prefix when u and v both hold, otherwise the S prefix. Use linear time and space after receiving the curves, including validation and reconstruction. Avoid storing every prefix set. Exact prefix sums of label IDs recover the new label by subtraction once containment is known.

## Acceptance tests

- Fixture A returns (0, 1, 2) and attains 38/9 at rank two. GLP-01 still returns S.
- Forward veto with S = (0, 1, 2), F = (1, 2, 0), S losses (0, 1, 4, 6) and F losses (0, 2, 3, 6) returns S.
- Backward veto with S = (0, 1, 2, 3), F = (3, 0, 1, 2), S losses (0, 2, 4, 6, 8) and F losses (0, 1, 5, 7, 8) returns S.
- Include all ties and common cuts. In tests only, enumerate possible prefix choices for up to four labels with the baseline fixed and all relative permutations and win/tie/loss patterns on differing masks. Give rank i a baseline loss of 3i and a candidate loss of 3i plus −1, 0 or 1, using 0 offset for equal masks. Compare the output to the pointwise best feasible losses and check exact nesting. Do not reuse the production recurrence as the oracle.

Record completion in the [queue](README.md) after both test runs. Stop after GLP-02.
