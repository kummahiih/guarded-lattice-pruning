# GLP-04 · Build a grouped sensitivity baseline

[Queue and test command](README.md) · [Fixtures A–C](fixtures.md) · [Grouped loss](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/03-published-algorithms.md#fixed-bias-reconstruction-objective)

## Prompt

Add `static_order(W, H, groups)` and `loss_curve(W, H, groups, order)` in the package, with `tests/test_sensitivity.py`. Use GLP-03 directly for this reference path. Keep the grouping and coordinate expansion in one reusable place.

A group is a tuple of original coordinate IDs. Its position in the outer tuple is its stable label. Require nonempty equal-width groups covering every coordinate exactly once. Allow noncontiguous members. Compute each group's loss by deleting that whole group from the original layer and refitting. Sort by increasing (loss, group ID). Return the order and scores in label order.

For an arbitrary valid group permutation, return the n+1 exact losses of all prefix masks. Each fit targets the original layer. A caller can now choose a budget from static scores alone. Defer greedy updates, inverse-based shortcuts and reverse elimination.

## Acceptance tests

- For A, recover scores (11/9, 3, 11/4), order (0, 2, 1) and both published curves when supplied their respective orders.
- For B, the single joint group scores 6. The two individual scores sum to 3. Equal singleton losses put label 0 first.
- With four identity-moment coordinates, W = (1, 2, 3, 4) and groups ((0, 2), (1, 3)), expect scores (10, 20) and static losses (0, 10, 30).
- For C, changing the sign leaves the static scores unchanged. Reject overlaps, gaps, mixed widths, out-of-range members and invalid group orders.

Run the focused file and full suite. Record completion in the [queue](README.md) and stop after GLP-04.
