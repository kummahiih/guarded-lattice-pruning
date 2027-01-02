# AJAX-06 · Collect real Ajax calibration inputs

[Ordered queue](../README.md#ajax-9b) · [Ajax contract](README.md) · [Tests and handoff](README.md#tests-and-handoff)

**Prerequisites** — AJAX-05. Use generated fixtures for unit tests. Completion also requires the authorized real run described below.

## Assignment

Create the offline calibration runner. Test it first on a generated, multi-block fixture. Before the real run, freeze the selected text block, verified model and adapter revisions, tokenizer and chat template, context limit, valid-token rule, document-disjoint calibration, validation and final test splits, seeds, working limits, tolerances, damping policy and evaluation metrics. Verify actual Ajax shapes against AJAX-01. Use the same frozen inputs for competing orders. Keep final test data sealed until model choices are fixed.

Stream valid rows entering `down_proj` after the gated product. Account for the adapter throughout the upstream teacher. Preserve sequence boundaries, positions, attention state and causal masks. Reset state between independent examples. Use bounded chunks, explicitly widen BF16 activations to FP32 or FP64 before calling the tensor collector, and accumulate in FP64. Avoid retaining all hidden states or loading all weights on CUDA.

Require an authorized real run for completion. Compare the streaming path to a stock teacher with the adapter active on a bounded sample. Compare predicted and measured peaks. Record any offloading, input replay recipe and whether the memory budget held. Include a bounded command for the next desktop run.

## Acceptance checks

- Test padding, uneven chunks, document overlap, repeated iteration, missing rights, unsupported metadata, a token cap and state leakage. Prove capture uses the post-gating product rather than a single branch.
- Match the direct tiny moment and count valid rows exactly. On the real block report shape, count, symmetry, scale, conditioning diagnostics and whether raw or explicitly shifted fitting is feasible. Fewer independent rows than input width imply rank deficiency.
- Confirm teacher parity at zero pruning under the frozen tolerance. Keep a reproducible aggregate report and private replay inputs. A model card or random tensor cannot replace this run.

## Verify and hand off

Add `tests_optional/ajax/test_ajax_calibration.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/ajax -p 'test_ajax_calibration.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the experiment in `doc/results/ajax-06/README.md` and link it from the queue. Follow [AGENTS.md](../../../AGENTS.md), record evidence under AJAX-06 and stop after this assignment.
