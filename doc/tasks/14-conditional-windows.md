# GLP-14 · Generate a conditional window order

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Add a separate exact `window_order` generator for [disjoint windows](../04-filtration-candidates.md#preserve-the-original-geometry-locally) of the static order. Limit each to 1–8 whole groups and include the short final window. For earlier deleted coordinates A and the current block C, obtain H_CC − H_CA H_AA⁻¹ H_AC by forward elimination in static order. Reuse the elimination across windows. Use original weight-column scales.

Run the small exact flag on each conditional block. Reindex local ties by original group ID, concatenate the refinements and expose which windows fell back to static for zero scales. Never call this a global canonical filtration. Supply the resulting order to GLP-12 and score it against the full layer. Do not replace the default challenger.

## Acceptance checks

- For every subset R of each small window, compare its scaled determinant to Δ(A ∪ R) / Δ(A) on positive-scale fixtures. Include noncontiguous groups, both G examples and a final one-group window. Check the window boundaries equal static prefix sets.
- With a single full window recover the exact order. With width one recover static. Test invalid sizes, zero scales and more than eight total groups without global enumeration.
- On F with windows of three, require the two-pass rank-two loss of 38/9 and the segment guard’s static loss of 23. Assert the absence of global stage claims. A bad full moment must raise even when a window falls back.

## Verify and hand off

Use standard-library tests. Run the full suite after the focused check. Add `tests/test_conditional_windows.py`.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_conditional_windows.py' -v
```

Record the actual outcome under GLP-14 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
