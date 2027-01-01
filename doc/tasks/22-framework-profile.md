# GLP-22 · Review the optional CPU model environment

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Use GLP-18's evidence checks for a separate, minimal CPU-only framework profile. Review the required tensor framework, stock BERT integration, tokenizer and Safetensors reader, including transitives, native code and any automatically included networking components. Recheck the [security plan](../11-threat-model.md) and fresh vendor, advisory and release records. Justify each added dependency and exclude unneeded extras. Record platform-specific hashes, static findings, scanner coverage and residual risks.

Define a testable runtime policy for stock local classes, offline execution, prohibited pickle and remote-code paths, explicit file roles and no credentials. Keep installation, model acquisition and execution separate from this review.

## Acceptance checks

- Test profile inventory completeness and rejection of undeclared native packages, unreviewed changes and expired exceptions with local metadata fixtures.
- Test rejection of remote code, custom classes, unsafe serialization, automatic fallback to network retrieval and missing pinned local assets before any loader call. Include a permitted stock local case.
- Publish the review outcome and precise limitations. A hold blocks framework execution. The original reference suite must still pass in a standard-library-only process.

## Verify and hand off

Use standard-library tests with local review fixtures. Assess actual provenance separately from fixture results. Add `tests/test_framework_profile.py`.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_framework_profile.py' -v
```

Record the actual outcome under GLP-22 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
