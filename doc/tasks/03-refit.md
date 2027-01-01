# GLP-03 · Refit one mask exactly

[Queue and test command](README.md) · [Fixtures A and B](fixtures.md) · [Objective and assumptions](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/03-published-algorithms.md)

## Prompt

Implement `refit(W, H, deleted)` in `src/guarded_lattice_pruning/reconstruction.py` and add `tests/test_refit.py`. Accept an m-by-d weight matrix, a d-by-d symmetric positive definite input moment and distinct deleted **coordinate** IDs. Return retained IDs in original order, the compact m-by-p weight rows and exact summed squared loss. Keep the output bias fixed and outside the solve.

Use standard-library rational arithmetic. A small exact factorization or elimination with explicit positive-pivot checks is sufficient. Validate the full moment even if only a subset is retained. Solve for the retained weights V using the retained index list T.

$$
H_{TT}V^\top=H_{T,:}W^\top.
$$

Compute the loss independently from the difference between W and the zero-padded refit contracted with H over every output. Never form a full inverse. Retain all eligible zero-weight regressors. Document that rank-deficient moments are unsupported in this initial path.

## Acceptance tests

- Fixture B gives coefficient and loss 3/2 after deleting coordinate zero. Without deletions return the original rows and zero loss. Complete deletion returns one empty row per output and loss 6.
- Fixture A after deleting (0, 1) gives retained ID 2, coefficient 14/9 and loss 38/9.
- With H from B and W = (1, 0), deleting coordinate zero must use the initially zero-weight predictor. Expect coefficient 1/2 and loss 3/2.
- Stacking two identical output rows preserves each fitted row and doubles the loss. Check malformed dimensions, invalid IDs, asymmetry, singularity and indefiniteness.

Run the focused file and full suite. Record completion in the [queue](README.md) and stop after GLP-03.
