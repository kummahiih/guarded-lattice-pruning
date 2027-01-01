# GLP-24 · Prepare the MiniLM trial and validate local inputs

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Prepare a small read-only preflight for the [first model trial](../09-models-and-export.md#the-first-three-model-trials). Use the existing manifest and reviewed profiles. Resolve the exact stock architecture, config, tokenizer, model and retrieval data rights at immutable revisions. Validate bounded metadata, allowed tensor keys, shapes, offsets, dtypes and resource estimates before allocation. Include masked mean pooling, normalization, maximum sequence length, excluded padding and document-disjoint split identities.

Freeze the seven requests, realized widths, baseline and restricted arms, seeds, environment, memory and timing caps, acceptance metrics and exclusions in a reviewable protocol. Use local synthetic metadata for the tests. Do not acquire weights or run inference in this task.

## Acceptance checks

- Exercise a positive miniature manifest and failures for wrong shape, out-of-bounds offset, inconsistent config, unsupported dtype, excessive resource use, custom code, missing data rights and split leakage.
- Verify at least three feasible reduced widths, matched budgets and measurement settings. Distinguish documented registry metadata from independently approved local hashes.
- Record any outstanding input or approval gaps. A test fixture cannot authorize a pretrained run. Do not put files, credentials, private rows or private paths into the report.

## Verify and hand off

Use local metadata and standard-library tests. No pretrained execution is needed. Add `tests/test_minilm_preflight.py`.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_minilm_preflight.py' -v
```

Record the actual outcome under GLP-24 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
