# GLP-15 · Measure the optimized reference paths

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Build a small deterministic comparison runner outside the library and test its metric calculations. Use A–G plus the exact two-output matrix construction in [the archived timings](../results/reference-mvp/diagnostics/glp_measure.py). Compare direct static, shared static, recomputed greedy, available global flags and conditional windows. Evaluate each challenger separately, unguarded and with both guards. Include a same-window swap control. Record requested and realized budgets, fallbacks, distinct masks, strict wins, reachable wins, ties and per-rank gains.

Use a separate, bounded local profiling command for the fixed inputs only. Preserve the original [validation directory](../results/reference-mvp/README.md). Write a short new report under `doc/results/` with the command, environment, counts, timing ranges, preparation versus forward cost and limitations. No external files or model downloads.

## Acceptance checks

- Check metric denominators, including no distinct masks and no wins. Use A for a reachable win, a recorded dead-end guard fixture for a blocked win, and E for crossing curves. Never count shared masks as wins.
- Check direct versus optimized equality before reporting timing. Count actual full refits, sweeps and flag evaluations. Compare the same requested budgets at (width, groups) = (8,8), (24,8) and (24,24). Identify static fallback explicitly.
- Keep unit tests independent of clock speed. Report the D and E shape changes, the D off-calibration reversal and any negative results. Keep timings out of pass/fail criteria. No pretrained claim.

## Verify and hand off

Use standard-library tests. Run the full suite after the focused check. Add `tests/test_reference_metrics.py`.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_reference_metrics.py' -v
```

Record the actual outcome under GLP-15 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
