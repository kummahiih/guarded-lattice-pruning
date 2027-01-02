# AJAX-08 · Compare guarded Ajax pruning orders

[Ordered queue](../README.md#ajax-9b) · [Ajax contract](README.md) · [Tests and handoff](README.md#tests-and-handoff)

**Prerequisites** — AJAX-07. Use generated fixtures for unit tests. Completion also requires the authorized real run described below.

## Assignment

Extend AJAX-07 into a paired study on the same real block. Freeze the arms and [experiment protocol](../../10-experiments.md) before validation. Include the uncompressed teacher, seeded random, magnitude, static joint sensitivity, a bounded conditional lattice proposal, a matched non-lattice proposal, and recomputed greedy where the declared resource cap permits. Exercise exact enumeration on tiny fixtures only. Label the real window order as restricted.

Use [matched_budgets](../../../src/guarded_lattice_pruning/evaluation.py) for 10%, 20%, 30%, 40%, 50%, 60% and 75% requested deletions. Keep the 12.5% pilot separately. Compare each challenger alone against the same baseline with segment and two-pass guards, scoring every rank even when exporting a subset. Hold group width, alignment, calibration data, metric, storage and evaluation inputs fixed. No multi-candidate optimality claim.

Report raw and guarded performance, including zero gains and regressions. Use at least three seeded calibration samples, paired uncertainty estimates and a prespecified rule for selecting the next experiment on validation data.

## Acceptance checks

- Reproduce known improvement and no-switch cases from the [exact fixtures](../fixtures.md). Check nesting, identical masks, tie handling, rounded-width collisions, disabled greedy, numerical vetoes and a cast reversing a gain.
- Count distinct winning masks, gains retained by nesting, accepted challenger masks and post-cast wins separately. Give denominators, including the zero-win case. Recheck stored fits against the stored static baseline and record conservative fallbacks.
- Run the real comparison, mapping every request to an actual width or an exclusion with reason. Include at least three feasible reduced widths, calibration and validation curves, costs and measured uncertainty. Do not select on the final test split.

## Verify and hand off

Add `tests_optional/ajax/test_ajax_candidates.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/ajax -p 'test_ajax_candidates.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the experiment in `doc/results/ajax-08/README.md` and link it from the queue. Follow [AGENTS.md](../../../AGENTS.md), record evidence under AJAX-08 and stop after this assignment.
