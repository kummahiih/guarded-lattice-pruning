# GLP-18 · Review the CPU numerical environment

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Prepare a CPU-only numerical profile for the smallest appropriate FP64 backend. Follow the [dependency assessment](../12-dependencies.md) and [scanner bootstrap](../13-scanner-bootstrap.md). Reassess current primary sources and dated advisory evidence. Before installing or trusting anything, review the scanner itself, its dependency closure, verifier, signatures, static artifact findings and alternatives. Include Python ABI, platform, installer, backend, native math libraries, source revisions, licenses and hashes. Reuse an existing review if it covers the actual environment.

Add a small standard-library consistency check for the evidence inventory. Keep the assessment and reviewed metadata in a versioned document. Record unresolved items and a clear hold or reviewed decision. Do not select or run an unreviewed scanner. Installing software is a separate action requiring applicable approval.

## Acceptance checks

- Test a minimal complete record and failures for missing transitive or native entries, unsigned or unmatched evidence, unpinned artifacts, stale review, expired exceptions and count discrepancies. Reconcile aliases without suppressing findings.
- Include dated provenance and at least two applicable advisory sources for the candidate profile. Document which checks could actually be performed. Never infer safety from a passing schema test.
- A completed review can conclude with a hold. GLP-19 needs a usable reviewed profile. Report exactly what would resolve a hold without bypassing it.

## Verify and hand off

Use standard-library tests with local review fixtures. Assess actual provenance separately from fixture results. Add `tests/test_profile_review.py`.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_profile_review.py' -v
```

Record the actual outcome under GLP-18 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
