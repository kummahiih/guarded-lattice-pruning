# GLP-12 · Guard an externally supplied order

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Add an explicit way to pass one group permutation to `plan` and forward it through `compact_network`. For example, extend `candidate` to accept a sequence of IDs alongside `"exact"` and `None`. Preserve existing calls and reject unknown strings. Validate and snapshot the order. Recompute its full loss curve against the planner's own original inputs. Do not accept caller-supplied scores or executed callbacks.

A supplied challenger bypasses global enumeration, works above eight groups, has no global exposed masks and is not a fallback. Document how callers can compare greedy and lattice in separate two-order runs.

## Acceptance checks

- Use F to confirm the 38/9 versus 23 rank-two choice with two-pass and the segment veto. Prove the exhaustive flag was not called. Default mode still documents the nine-group fallback.
- Compare greedy versus static on E using both guard functions as independent expected paths. Check the raw greedy curve and the selected curve separately.
- Exercise a copy of static, a zero-weight column, mutated caller lists, duplicates, omissions, booleans and out-of-range IDs. Reject invalid orders before expensive scoring.
- On D compare the compact output to the padded refit at both nonzero budgets. Keep all existing smoke tests passing.

## Verify and hand off

Use standard-library tests. Run the full suite after the focused check. Add `tests/test_supplied_order.py`.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_supplied_order.py' -v
```

Record the actual outcome under GLP-12 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
