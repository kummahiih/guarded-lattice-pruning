# AJAX-07 · Compress one real Ajax MLP

[Ordered queue](../README.md#ajax-9b) · [Ajax contract](README.md) · [Tests and handoff](README.md#tests-and-handoff)

**Prerequisites** — AJAX-06. Use generated fixtures for unit tests. Completion also requires the authorized real run described below.

## Assignment

Use the frozen AJAX-06 teacher, moment and validation stream. Start with one reproducible static sensitivity baseline using [the tensor planner](../../../src/guarded_lattice_pruning/torch_backend.py). Declare group partition, order ties, damping, storage dtype and target before measuring. For the planning shape use groups of 32 and 12.5% deletion. If the admitted model differs, compute and record a legal budget before running.

Build a compact gated MLP with a refitted down projection. Compare it to both the immutable teacher and the zero-padded refit on the same valid rows. Re-evaluate the coefficients actually used after any cast, including BF16 if deployed. Keep a one-block change in memory. A shared-width stock configuration cannot describe this heterogeneous probe.

Produce the first real pruning report with the hardware, retained count, parameter and byte differences, preparation time, peak memory, calibration and validation error, and observed block latency. Use synchronized paired measurements for device timing.

## Acceptance checks

- Exercise the entire path on a small generated block, including zero pruning, mismatched IDs, cast drift, an over-budget request and original-weight preservation.
- On the approved real target verify that all three operators execute the smaller shapes. For 12,288 to 10,752 at hidden width 4,096 expect 18,874,368 fewer base weights, or 36 MiB at two bytes each. Account for the adapter separately.
- Check compact versus padded parity after casting. Report raw error versus teacher and the optimized calibration loss separately. A measured quality or latency regression is a valid result. Reserve whole-model claims for AJAX-10.

## Verify and hand off

Add `tests_optional/ajax/test_ajax_one_block.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/ajax -p 'test_ajax_one_block.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the experiment in `doc/results/ajax-07/README.md` and link it from the queue. Follow [AGENTS.md](../../../AGENTS.md), record evidence under AJAX-07 and stop after this assignment.
