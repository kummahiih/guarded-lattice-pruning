# GLP-13 · Stream exact calibration rows

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Update `Network.calibration_moment` and `compact_network` to consume calibration rows once. Accumulate exact post-bias, post-ReLU outer products and a count. Divide once by the total row count. Support one-shot generators alongside existing sequences. Keep only the current row, its activations and a width-squared accumulator. Preserve fixed consumer bias and the existing moment definition.

Use [the calibration measurements](../results/reference-mvp/diagnostics/logs/measure.log) as context. Do not cache activations or convert the full iterable to a sequence.

## Acceptance checks

- For D and E, compare lists, generators, uneven partitions chained into one stream and repeated rows. Check exact equality of moments, plans and compact outputs.
- Include rational and negative inputs and nonzero producer biases. Detect empty input, a malformed final row, non-exact entries and a singular calibration at the correct operation. Never return partial output.
- Use an iterator that raises on a second traversal. Add a deterministic bounded-retention check or instrument row consumption to show each row is processed before the next. Document accumulator space and rational bit growth. Avoid machine-dependent memory assertions.

## Verify and hand off

Use standard-library tests. Run the full suite after the focused check. Add `tests/test_streaming_moment.py`.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_streaming_moment.py' -v
```

Record the actual outcome under GLP-13 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
