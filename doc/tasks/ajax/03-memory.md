# AJAX-03 · Estimate Ajax workspace before allocating tensors

[Ordered queue](../README.md#ajax-9b) · [Ajax contract](README.md) · [Tests and handoff](README.md#tests-and-handoff)

**Prerequisites** — AJAX-02. Use the standard library only.

## Assignment

Extend the [workspace planner](../../../src/guarded_lattice_pruning/gpu_memory.py) with a standard-library calculation for the gated block. Model separate phases for shard access, adapter application, calibration, scoring, windows, curves, refitting, storage conversion and staged export. Include resident layers, input transfers, live buffers and any raw and shifted moment copies. Count concurrently live storage once. Keep peak memory separate from cumulative disk use.

Use [the desktop limits](README.md#numerical-and-resource-contract). Report chosen chunks and tiles, peak phase, headroom and the limiting resource. Support a one-layer run and streaming across blocks. Do all arithmetic without allocating the proposed tensors. If an approved device and a bounded benchmark are available, compare one admitted synthetic shape with measured peaks outside test discovery. Otherwise state that peaks are estimates and require the first comparison in AJAX-06.

## Acceptance checks

- At 12,288 intermediate and 4,096 hidden channels check 1,152 MiB per square FP64 moment, 384 MiB per FP64 down matrix and 288 MiB for all three BF16 projection matrices. A separately materialized shifted moment costs another 1,152 MiB.
- With 32-channel groups, verify 384 groups, 48 deleted at 12.5%, 10,752 survivors and 18,874,368 fewer base weights per block. Also check a tiny shape and invalid divisibility.
- Cover exact fit, a one-byte shortfall, shrinkable tiles, oversized resident storage, stopping before allocation, and retaining versus streaming fits. A bounded layer schedule must avoid one resident moment per block.

## Verify and hand off

Add `tests/test_ajax_memory.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_ajax_memory.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Follow [AGENTS.md](../../../AGENTS.md), record evidence under AJAX-03 and stop after this assignment.
