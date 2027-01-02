# AJAX-09 · Prune the Ajax text stack one block at a time

[Ordered queue](../README.md#ajax-9b) · [Ajax contract](README.md) · [Tests and handoff](README.md#tests-and-handoff)

**Prerequisites** — AJAX-08. Use generated fixtures for unit tests. Completion also requires the authorized real run described below.

## Assignment

Generalize the selected AJAX-08 policy to all verified text blocks at one feasible budget. Keep a static control at the same width, even if it wins. Use the immutable teacher inputs for each layer and record how upstream drift will be measured. A sequentially recalibrated variant, if explored, is a separate experiment.

Stream one layer and one output variant at a time. Use one uniform retained count for the stock text configuration, with independent original IDs per block. Apply adapter updates exactly once, including non-MLP targets. Do not attach stale adapter factors to resized matrices. Preserve embeddings, residuals, norms, attention and linear-attention state, position handling, weight ties and vision tensors.

Write validated local shards to private staging. Track input identities, policy, output hashes and progress per block so an interruption can be resumed safely. Decide explicitly how the target loader handles MTP. Check auxiliary shapes against the new shared width, even if a loader ignores the keys. Preserve compatible auxiliary weights or document and test a matched MTP-disabled variant. Fail on unaccounted keys.

## Acceptance checks

- On a tiny stack test different keep sets at equal width, a rejected unequal width, unchanged unrelated tensors, repeated application, a corrupted checkpoint, resume after interruption and refusal to resume with changed inputs or policy.
- Verify peak live state stays bounded as block count grows. Reject an allocation before exceeding policy. Never overwrite the source or publish a partial export.
- For the real stack account for every text block, executed shapes, parameter totals, storage, per-layer fallbacks, accumulated drift, preparation time and resource peaks. Identify identical outputs so the same model cannot count as two independent variants.

## Verify and hand off

Add `tests_optional/ajax/test_ajax_stack.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/ajax -p 'test_ajax_stack.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the experiment in `doc/results/ajax-09/README.md` and link it from the queue. Follow [AGENTS.md](../../../AGENTS.md), record evidence under AJAX-09 and stop after this assignment.
