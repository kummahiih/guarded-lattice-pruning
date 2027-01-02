# AJAX-01 · Check the Ajax model and adapter inventory

[Ordered queue](../README.md#ajax-9b) · [Ajax contract](README.md) · [Tests and handoff](README.md#tests-and-handoff)

**Prerequisites** — GLP-16, GLP-17 and GPU-07. Use the standard library only.

## Assignment

Define a read-only description of one Ajax text block. Parse bounded local JSON for the model configuration, shard index, adapter configuration and tensor descriptions. Map text block IDs to the gate, up and down projections and any adapter factors. Distinguish the published backbone, adapter, vision, router and multi-token prediction tensors. Inventory non-MLP adapter targets too.

Use [GLP-16](../16-artifact-manifest.md) as the trust boundary. Its pilot file limits, stock filenames and retrieval data roles do not cover the whole Ajax snapshot. Specify a narrow, separate allowlist for the required roles, byte caps and hashes. Preserve existing defaults and test that the old profile stays strict. Record public source links, license fields, revisions when verified, and outstanding facts in `doc/results/ajax-01/README.md`. This is a metadata review only. Never infer adapter rank from a server option.

Use generated metadata only. This task can finish without live Hub access. Leave real identities explicitly unresolved when evidence is unavailable.

## Acceptance checks

- Use a two-block fixture with hidden width 4 and expansion 8. Check gate and up shapes `(8, 4)`, down shape `(4, 8)`, a compatible rank-two adapter, shard references and deterministic ordering.
- Reject duplicate keys, missing or misdirected shards, path traversal, custom loaders, unexpected quantization, wrong axes, conflicting widths, invalid adapter dimensions and resource excess. Distinguish a missing required adapter from a block with no adapter targets.
- Prove metadata inspection opens no weight payload, imports no tensor framework and needs no network. Separate a structurally valid fixture from permission to load real artifacts.

## Verify and hand off

Add `tests/test_ajax_inventory.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_ajax_inventory.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Follow [AGENTS.md](../../../AGENTS.md), record evidence under AJAX-01 and stop after this assignment.
