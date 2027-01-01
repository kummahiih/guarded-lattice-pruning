# GLP-06 · Compose the guarded planner

[Queue and test command](README.md) · [Fixtures A–C](fixtures.md) · [Architecture proposal](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/08-architecture.md)

## Prompt

Expose one small entry point in `guarded_lattice_pruning` for an exact, single-layer plan. Use `plan(W, H, groups, budgets, *, candidate="exact", guard="two_pass")` or document an equivalent interface consistent with earlier tasks. Add `tests/test_plan.py`.

Call the existing functions to construct static and candidate orders, evaluate every rank on the same inputs, select one nested path and reconstruct only the requested output fits. Allow `guard="segment"` and `candidate=None` for a static-only run. Keep candidate generation, scoring, selection and reconstruction separate. Do not copy their logic into the planner.

Return the input orders, exposed stages where available, loss curves, chosen deletion order, reason for any fallback, and requested fits keyed by deletion count. Include the retained IDs and exact loss for each fit. On an unsupported flag size or zero scale, fall back explicitly to static. Never hide invalid groups, budgets or moments behind this fallback.

## Acceptance tests

- For A with only budget 2 requested, compute every guard decision. The two-pass fit keeps column 2 with coefficient 14/9 and loss 38/9. The segment fit costs 23. Requesting every budget gives the same order and the same rank-two fit.
- For both signs in C, check that the winning pair changes with output direction despite identical input orders. Assert nesting, membership in the two allowed masks at each rank and pointwise loss no higher than static.
- For B, verify the static-only path with the flag generator unavailable. For nine singleton groups and for a zero scale, return the static result with the correct reason. Reject an invalid moment even on fallback.
- Deduplicate repeated budgets, accept zero and complete deletion for the mathematical plan, reject out-of-range budgets, and return no unrequested fit matrices. Confirm caller inputs remain unchanged.

Add one short usage example documenting the exact arithmetic, size cap and calibration-only scope. Run the focused file and full suite. Record completion in the [queue](README.md) and stop after GLP-06.
