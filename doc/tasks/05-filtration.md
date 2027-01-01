# GLP-05 · Construct the exact small flag

[Queue and test command](README.md) · [Fixtures A and C](fixtures.md) · [Algorithm 1](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/03-published-algorithms.md)

## Prompt

Add `exact_flag(W, H, groups)` and `tests/test_filtration.py`. Reuse GLP-04’s group checks. Return the refined deletion order, exposed group masks including both endpoints, and the minimum scaled determinant at each rank. Limit this exhaustive reference to at most eight groups. Reject larger inputs **before enumeration**. Reject zero weight columns for this generator. Neither case should disable static refitting.

For a group subset with expanded coordinate set J, compare the rational squared covolumes

$$
\Delta(J)=\det H_{JJ}\prod_{i\in J}\|W_{:i}\|_2^2,\qquad \Delta(\varnothing)=1.
$$

Enumerate subsets by rank in lexicographic label order. Keep the first minimum per rank. On the lower hull of log costs for equal group widths, remove middle rank h between a and r whenever

$$
\Delta_h^{r-a}\geq\Delta_a^{r-h}\Delta_r^{h-a}.
$$

Here $\Delta_j$ denotes the minimum at rank j. This comparison removes collinear interior points without evaluating logs or square roots. Check that exposed masks are strictly nested and append entering labels in increasing ID order. Report intermediate refinements separately from exposed masks.

## Acceptance tests

- Fixture A has minima (1, 3, 11, 33), exposed ranks (0, 1, 3) and order (1, 0, 2). Rank two is not an exposed stage.
- For C, recover (0, 2, 1, 3) with all ranks exposed for both signs.
- With identity H and all unit-norm columns, retain just the two endpoints and refine by label. With W = (2, 1) and identity H, select label 1 first. This catches omitted normalization.
- With identity H, W = (1, 2, 3, 4) and groups ((0, 2), (1, 3)), the rank minima are (1, 9, 576). Test rejection of nine groups and zero scales.

Run the focused file and full suite. Record completion in the [queue](README.md) and stop after GLP-05.
