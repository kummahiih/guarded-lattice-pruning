# GLP-23 · Physically narrow a locally constructed BERT

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

In the reviewed framework profile, construct a tiny stock BERT encoder locally from a fixed configuration and deterministic weights. Use two blocks with a common smaller intermediate width and different retained IDs. Capture valid post-activation inputs to the FFN consumer. Slice producer rows and biases, install refitted consumer columns and preserve consumer bias, residual width, normalization, embeddings and attention. Update the shared configuration. See [physical compression](../09-models-and-export.md#make-the-compressed-model-executable).

Save only the required stock configuration and Safetensors weights to a temporary directory. Reload in a clean, offline process with no GLP model subclass. Never download weights for this task.

## Acceptance checks

- Check a no-op, one actual narrowing and invalid per-block requests. Verify every tensor dimension and retained-ID order, unchanged unrelated tensors and smaller parameter count.
- Compare outputs before and after reload and against a full-width zero-padded refit in evaluation mode on padded and unpadded examples. Exclude padding from calibration. Check that the original object is unchanged.
- Assert stock class reload, strict key agreement, no network and no custom Python or pickle files. Measure serialized bytes separately from parameter counts.

## Verify and hand off

Use the reviewed model profile. Run the standard-library and numerical suites separately. Add `tests_optional/models/test_bert_adapter.py`.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/models -p 'test_bert_adapter.py' -v
```

Record the actual outcome under GLP-23 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
