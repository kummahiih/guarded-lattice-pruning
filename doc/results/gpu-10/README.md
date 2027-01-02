# GPU-10 · Audited FP32 planning

The contributor ran [`90f1aae`](https://github.com/kummahiih/guarded-lattice-pruning/commit/90f1aae6cf6cae3a847dcbebfd0aa7e981a1dc98) from [PR #42](https://github.com/kummahiih/guarded-lattice-pruning/pull/42) on the [designated desktop](../gpu-02/desktop.md). The same PyTorch `2.16.0+cu132` build reported CUDA 13.2 and an NVIDIA GeForce RTX 4070 Ti. All four runs finished with `OK` and no reported skips.

| GLP_TEST_DEVICE | Discovery pattern | Passed | Suite time |
|---|---|---:|---:|
| `cpu` | `test_torch_precision.py` | 17 | 0.243 s |
| `cpu` | `test_*.py` | 115 | 0.640 s |
| `cuda:0` | `test_torch_precision.py` | 17 | 0.806 s |
| `cuda:0` | `test_*.py` | 115 | 2.186 s |

The full suite includes the 17 [precision tests](../../../tests_optional/torch/test_torch_precision.py). They exercised FP32 scores and sweeps, FP64 replay, comparisons after storage casts, precision restoration and memory rejection. The full CUDA run warned that Triton 3.9 enabled fusion with `TRITON_DEFAULT_FP_FUSION` unset and that the default would change in 3.10.

These are functional checks of the [precision policy](../../../README.md#audit-fp32-planning). The suite times include setup and validation and cannot establish a speed advantage. Separate standard-library discovery passed all 332 tests without skips.
