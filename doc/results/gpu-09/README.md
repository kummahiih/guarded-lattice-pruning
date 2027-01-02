# GPU-09 · Recomputed greedy pruning on CPU and CUDA

The contributor tested [`5c5c802`](https://github.com/kummahiih/guarded-lattice-pruning/commit/5c5c802921de1f19a3f4f636e5e494656b033cfb) from [PR #37](https://github.com/kummahiih/guarded-lattice-pruning/pull/37) with the same PyTorch `2.16.0+cu132` build on both devices. PyTorch reported CUDA 13.2 and an NVIDIA GeForce RTX 4070 Ti. All four runs finished with `OK` and no reported skips.

| GLP_TEST_DEVICE | Discovery pattern | Passed | Suite time |
|---|---|---:|---:|
| `cpu` | `test_torch_greedy.py` | 17 | 0.231 s |
| `cpu` | `test_*.py` | 98 | 0.580 s |
| `cuda:0` | `test_torch_greedy.py` | 17 | 0.684 s |
| `cuda:0` | `test_*.py` | 98 | 1.948 s |

The full suite includes the 17 [greedy tests](../../../tests_optional/torch/test_torch_greedy.py). They cover exact extension choices, the independent loss sweep, both guards, failed updates and a refit error in a small output alongside a much larger one. The times include test setup and validation and cannot establish a speed advantage.

The full CUDA run emitted a Triton warning. With `TRITON_DEFAULT_FP_FUSION` unset, Triton reported that fusion was enabled by default in 3.9 and would default to disabled in 3.10. The run used the existing setting.

An earlier attempt at the same revision selected PyTorch `2.16.0+cpu`. Both CPU suites passed. CUDA initialization failed, with 17 failures in the focused suite and 214 failures and one error including subtests in the full suite. Selecting the repository's CUDA environment explicitly resolved this issue.

## Acceptance

The maintainer designated the Ubuntu desktop as the formal CPU and CUDA validation environment and accepted these four runs at `5c5c802` for the GPU-09 merge. The separate [GPU-02 desktop review](../gpu-02/desktop.md#evidence-needed-to-change-the-decision) still tracks independent artifact, native library, driver and advisory checks.
