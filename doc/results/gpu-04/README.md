# GPU-04 · FP64 refitting on CPU and CUDA

The contributor ran the [refit tests](https://github.com/kummahiih/guarded-lattice-pruning/blob/71bf3a51f191c5e619459feb2e6e318e35d3a80f/tests_optional/torch/test_torch_refit.py) and the full PyTorch suite after updating to [71bf3a5](https://github.com/kummahiih/guarded-lattice-pruning/commit/71bf3a51f191c5e619459feb2e6e318e35d3a80f), the merge of [PR #27](https://github.com/kummahiih/guarded-lattice-pruning/pull/27). Every test name in the desktop console output matched the corresponding discovery pattern at that revision.

| Device | Discovery pattern | Passed | Failures, errors or skips | Suite time |
|---|---|---:|---:|---:|
| `cpu` | `test_torch_refit.py` | 14 | 0 | 0.232 s |
| `cpu` | `test_*.py` | 27 | 0 | 0.239 s |
| `cuda:0` | `test_torch_refit.py` | 14 | 0 | 0.692 s |
| `cuda:0` | `test_*.py` | 27 | 0 | 0.680 s |

The full suite includes the 14 refit tests and 13 calibration tests. PyTorch warned that NumPy was unavailable at import. All four runs finished with `OK`. The times include setup and validation and cannot establish a speed advantage.

## Coverage

- The refit tests compared compact weights, retained IDs and losses with the exact implementation across 88 undamped masks and 8 damped masks. They independently checked the padded residual objective and the damping penalty.
- The tests exercised a streamed moment, multiple output tile widths, fixed bias, input preservation, small positive pivots and rejection of unreliable systems. Injected failures checked factor status and residual handling.
- Separate standard-library discovery at the merge passed 248 tests with site packages disabled and no skips. This included 20 memory tests and 13 exact refit tests.

## Reproduction

From the repository root in an environment approved for the selected devices, run the focused and full checks.

```sh
for device in cpu cuda:0; do
    for pattern in test_torch_refit.py 'test_*.py'; do
        echo "=== $device $pattern ==="
        GLP_TEST_DEVICE="$device" PYTHONPATH=src python -B -P -m unittest discover \
            -s tests_optional/torch -p "$pattern" -v
    done
done
```

## Scope

The transcript confirms functional results for this revision. It does not identify the exact PyTorch build, CUDA runtime, driver or GPU model. The [GPU-02 environment review](../gpu-02/README.md) remains open.

These desktop results are accepted for GPU-04 development at the tested revision only. This decision grants no release or later-task environment approval.
