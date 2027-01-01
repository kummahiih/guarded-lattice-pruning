# GPU-12 · Measure CPU versus CUDA on desktop-sized layers

[Ordered queue](../README.md#gpu-optimizer) · [GPU contract and tests](README.md) · [Fixtures A–G](../fixtures.md)

**Prerequisite** — GPU-11. A real CUDA run in an approved environment is required for completion.

## Assignment

Add a bounded, repeatable optimization benchmark outside test discovery and a small test for the reporting logic. First use the same reviewed torch build and identical inputs on CPU and CUDA. Measure FP64 and the audited FP32 policy separately. Fix CPU thread counts, orders, seeds, valid calibration rows, chunking, damping, grouping and requested fits for each paired case. Include no-fit scoring and end-to-end optimization with one and several exports. Compare against the current optimized CPU path if available.

Begin at widths 768, 1,536 and 4,096. Attempt 11,008 and 12,288 only after memory and time preflight. For the last shape use 4,096 outputs. Keep at most one layer resident, stream chunks and release completed fits. Distinguish supplied well-conditioned moments from actual calibration. For a full-rank undamped moment use enough independent rows. Never disguise rank deficiency with automatic jitter. Cap exhaustive greedy checks separately.

Measure calibration, grouped scoring, proposal generation, full curves, CPU selection, auditing, output reconstruction and transfers. Report synchronized wall time through usable output, plus CUDA events for device work. Separate cold and warmed runs. For short runs report all samples. Report repetition counts, median and p95 when adequately sampled, peak allocated and reserved device bytes, independent process GPU memory if available, peak host RSS, disk, fallbacks and numerical error. Avoid adding overlapping stage times to infer total speedup.

## Acceptance checks

- Test aggregation, units, paired ratios, failed cases, missing memory measurements, and the difference between a skipped oversized case and an actual result. Document the command, settings and a clean device-worker procedure.
- Run at least one matched nontrivial case on a real CUDA device. Record the actual card. Only call it an RTX 4070 Ti result when measured there. List declined shapes and reasons. A CPU-only run or dry run cannot close the task.
- Add a new report under `doc/results/` showing where each device wins at matched quality, or that no crossover was observed. Preserve the original evidence. No timing threshold in CI, automatic backend promotion, model download or inference-speed claim.

## Verify and hand off

Add `tests_optional/cuda/test_cuda_benchmark.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/cuda -p 'test_cuda_benchmark.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the outcome under GPU-12 in the main queue and follow [AGENTS.md](../../../AGENTS.md). Stop after this assignment.
