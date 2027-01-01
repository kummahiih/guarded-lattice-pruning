# GLP-11 · Use shared scores and sweeps in the planner

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Wire GLP-09 and GLP-10 into `plan`. Keep the direct functions callable for tests. Score each distinct complete order once. If orders coincide, reuse the curve. Use a single agreed loss at common prefix masks. Recover the selected losses with prefix containment or source markers in linear time, without building every prefix set. Preserve the existing return contract, fallbacks and guard semantics.

Only reconstruct each distinct requested budget once. Keep the exact flag cap. Separate its subset-factorization cost from scoring and reconstruction. See the [original profile](../results/reference-mvp/README.md#profiling-a-single-midpoint-budget).

## Acceptance checks

- Compare selected and alternative curves, order, exposed masks, fallback reason, retained IDs, compact weights and losses against the original direct pipeline on A–F, both guards and static-only mode.
- Exercise identical orders, equal masks reached in different orders, no requested fits, repeated and unsorted budgets, complete deletion, zero columns and more than eight groups.
- Count actual reconstruction calls through every import site. For one midpoint budget the eight-group exact case should drop from 27 full refits to one. For no budgets expect zero. Assert one sweep per distinct order, at most two, and unchanged complete guarding for sparse requests.
- Keep the archived profiling scripts and hashes unchanged. They record historical call counts.

## Verify and hand off

Use standard-library tests. Run the full suite after the focused check. Add `tests/test_planner_reuse.py`.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_planner_reuse.py' -v
```

Record the actual outcome under GLP-11 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
