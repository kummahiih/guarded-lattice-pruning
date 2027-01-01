# GLP-16 · Verify local artifact manifests

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Add a standard-library validator for one immutable local staging directory and an independently trusted manifest. Follow the [admission policy](../11-threat-model.md#hugging-face-model-admission-policy). Record source identity, a full immutable revision, license review reference, explicit roles and paths, lengths, SHA-256 values and per-file, count and aggregate limits. Use bounded parsing and streaming hashing. Separate model and dataset permissions. Make the result identify the verified snapshot.

This step only checks inventory and bytes. Never import repository code, deserialize model contents, fetch a remote resource or accept a digest computed from the same untrusted directory as approval.

## Acceptance checks

- Use tiny temporary files to test one valid manifest, digest and length mismatches, missing and extra files, duplicate names or JSON keys, normalization collisions, absolute paths, traversal, links, forbidden extensions and exceeded caps. Reject mutable revisions and missing rights evidence.
- Require regular files inside the staging root, deterministic failures and no partial acceptance. Explain the immutable staging assumption and what remains for format and shape checks.
- Verify that the tests run without networking, model files, a scanner, or optional libraries.

## Verify and hand off

Use standard-library tests. Run the full suite after the focused check. Add `tests/test_artifact_manifest.py`.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_artifact_manifest.py' -v
```

Record the actual outcome under GLP-16 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
