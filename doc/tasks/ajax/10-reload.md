# AJAX-10 · Reload and evaluate compressed Ajax

[Ordered queue](../README.md#ajax-9b) · [Ajax contract](README.md) · [Tests and handoff](README.md#tests-and-handoff)

**Prerequisites** — AJAX-09. Use generated fixtures for unit tests. Completion also requires the authorized real run described below.

## Assignment

Complete the [stock export contract](../../09-models-and-export.md#export-contract) for AJAX-09. Export minimal stock configuration, approved tokenizer assets, shard index and Safetensors. Update the text intermediate width only where required. Preserve compatible ties, cache semantics, prompt formatting and the chosen adapter and MTP policy. Explicitly reconcile every key, including any the upstream loader normally ignores.

Reload in a clean offline process with the reviewed stock class, no GLP model subclass and no custom repository code. Compare a bounded forward pass and cached decoding to the in-memory or independently streamed compressed reference. Measure one model at a time with the same context, batch, generation length, placement policy and warmup. Disclose unavoidable placement differences and distinguish them from pruning effects.

Freeze selected variants before opening the final test split. Reserve the quantization comparison in that protocol or use a separate untouched split for AJAX-11. Compare original Ajax, static and the selected guarded model on held-out text. Include next-token negative log-likelihood and perplexity using valid shifted targets. Score any tool-use examples offline without invoking tools.

## Acceptance checks

- Test the tiny round trip, padded and unpadded inputs, cached versus uncached tokens, wrong width, missing or surplus keys, tokenizer mismatch, double adapter application and network denial.
- Require fresh-process stock reload of an actual smaller export. Verify physical tensor shapes, parameter and file bytes, logits within predeclared tolerances, and the intended cache and MTP behavior.
- Record paired quality with uncertainty, peak host and device memory, time to first token, prefill and decode throughput, latency distributions and preparation costs. Report any infeasible comparisons, equal variants and negative results. Keep model files local.

## Verify and hand off

Add `tests_optional/ajax/test_ajax_reload.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/ajax -p 'test_ajax_reload.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the experiment in `doc/results/ajax-10/README.md` and link it from the queue. Follow [AGENTS.md](../../../AGENTS.md), record evidence under AJAX-10 and stop after this assignment.
