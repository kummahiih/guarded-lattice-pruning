# GLP-23 · Desktop BERT results

The contributor reported **five passes in 5.043 seconds with no skips** for the [generated CPU BERT fixture](../../../tests_optional/models/test_bert_adapter.py). Both exports reloaded 39 tensors in fresh offline processes using the stock class. These measurements cover development only. The [framework review](../glp-22/README.md) remains open.

| Measurement | Original | Narrowed | Saved |
|---|---:|---:|---:|
| Intermediate channels per block | 12 | 6 | 6 (50%) |
| Model parameters | 1,720 | 1,516 | 204 (11.86%) |
| Safetensors bytes | 10,720 | 9,904 | 816 |
| Configuration bytes | 218 | 217 | 1 |
| Total file bytes | 10,938 | 10,121 | 817 (7.47%) |

In each of two blocks, removing six channels eliminates six producer rows of eight weights, six biases and six consumer columns of eight weights. The 204 removed FP32 parameters account for all 816 bytes saved in the weights file. The configuration shrank by one byte when the width changed from 12 to 6.

The fixture uses different retained IDs in each block. It refits on 13 valid post-GELU rows with damping of 0.0001. The checks compare hidden states and pooled outputs on padded and unpadded examples against a full-width zero-padded refit and against the reloaded model. Absolute and relative tolerances are `2e-6` and `2e-5`. These checks establish neither pretrained quality nor inference speed.

## Reproduction and limits

Follow the [desktop setup](../../../README.md#local-bert-development-test) and run from the repository root.

```sh
GLP23_LOCAL_DEV=1 PYTHONPATH=src python3 -B -m unittest discover \
  -s tests_optional/models -p 'test_bert_adapter.py' -v
```

The five names in the transcript cover every model test in [PR #40](https://github.com/kummahiih/guarded-lattice-pruning/pull/40). The transcript did not identify a Git revision or installed framework versions. The contributor also reported all six [NumPy FFN tests](../../../tests_optional/numerical/test_bert_ffn.py) passing with NumPy 2.6.0.

On merged revision [`3fb9f26`](https://github.com/kummahiih/guarded-lattice-pruning/commit/3fb9f268ef03940d385b840c3c2a4401f017a3e6), the worker passed all 317 standard-library tests and all 52 numerical tests without skips using CPython 3.12.16 and NumPy 2.3.5. A second standard-library run attempted no optional backend imports. Both default model commands stopped at GLP-22 during setup with zero tests run. The worker lacks the reviewed framework profile and model packages. Formal acceptance still requires the reviewed run.
