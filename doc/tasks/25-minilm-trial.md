# GLP-25 · Measure the first pretrained compression trial

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Use the frozen GLP-24 protocol and reviewed, authorized local inputs. This is a separate experiment. Verify authorization for the exact model, dataset and run before starting. Keep acquisition separate from inference. Recheck the admitted files, disable network access and keep credentials out of the runner. Test the runner on the local GLP-23 fixture first.

Compare original, static, restricted lattice and matched non-lattice proposals using the same full-layer objectives. Include raw and guarded paths. Use recomputed greedy on tractable sites and record any predeclared limits. Process one model and budget at a time. Follow the [measurement protocol](../10-experiments.md).

## Acceptance checks

- Test a dry run for budget deduplication, separate calibration and test inputs, load failures, a rejected cast and missing metrics. A dry run alone cannot close this task.
- Report all seven requests with realized or excluded widths, at least three physically smaller stock-reloaded exports, parameter and file bytes, peak memory, preparation time, paired latency and throughput. Record uncertainty, calibration and held-out losses, retrieval nDCG@10 and recall, distinct wins, accepted wins and fallback reasons.
- Publish a reproducible repository report with commands, approved identifiers, aggregate measurements, limitations and negative results. Test the report for completeness. Record resource regressions honestly. Never redistribute weights or datasets. Do not extrapolate a pilot to general model performance.

## Verify and hand off

Use the reviewed model profile. Run the standard-library and numerical suites separately. Add `tests_optional/models/test_minilm_trial.py`.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/models -p 'test_minilm_trial.py' -v
```

Record the actual outcome under GLP-25 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
