# AJAX-05 · Read one verified block with its LoRA updates

[Ordered queue](../README.md#ajax-9b) · [Ajax contract](README.md) · [Tests and handoff](README.md#tests-and-handoff)

**Prerequisites** — AJAX-04. Use generated local files in the applicable Ajax environment.

## Assignment

Build the offline reader described in AJAX-01 using generated local Safetensors shards. Start with one selected text MLP and a manifest for its base and adapter. Verify trusted inventory, bounded headers, byte ranges, dimensions and dtypes before materializing selected tensors. Reuse existing verification primitives. Keep the new role and size policy separate from the small-model defaults. Use an applicable reviewed Safetensors environment and document the minimal dependencies.

Test a supported linear LoRA update, `W_eff = W + s B A`. Read orientation, rank, scale, targets and overrides from validated metadata. Reject unsupported variants explicitly. Compare active and folded outputs in a declared accumulation dtype and audit casts. Preserve unrelated adapter targets for the full teacher. Apply each update exactly once. Keep the original snapshot read-only.

Run generated shards only. End with a documented inventory of what the first real run still needs, including loader and tokenizer versions, snapshot identities and resource checks.

## Acceptance checks

- Split a small fixture across at least two shards. Show that only requested tensors are materialized and that verification may still stream through all bytes. Bound temporary storage and release handles on success and error.
- At zero deletion match an independent active-adapter forward pass, including a non-unit scale, an untargeted projection and a target outside the selected block. Catch accidental double application.
- Reject tampering, symlinks, overlaps, truncated ranges, unapproved roles, mismatched base identity, missing adapter factors, wrong transpose and unsupported scaling. No remote code, pickle deserialization or network fallback.

## Verify and hand off

Add `tests_optional/ajax/test_ajax_reader.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/ajax -p 'test_ajax_reader.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Follow [AGENTS.md](../../../AGENTS.md), record evidence under AJAX-05 and stop after this assignment.
