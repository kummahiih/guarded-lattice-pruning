# GPU-03 · FP64 calibration on CPU and CUDA

The desktop run passed all 13 calibration tests on both CPU and CUDA. The contributor supplied the console output from [PR #24](https://github.com/kummahiih/guarded-lattice-pruning/pull/24) at commit [7440dce](https://github.com/kummahiih/guarded-lattice-pruning/commit/7440dce68070283fe97dd861325dc7633dda2cc8). The [tests](https://github.com/kummahiih/guarded-lattice-pruning/blob/7440dce68070283fe97dd861325dc7633dda2cc8/tests_optional/torch/test_torch_moments.py) exercise the [streaming implementation](https://github.com/kummahiih/guarded-lattice-pruning/blob/7440dce68070283fe97dd861325dc7633dda2cc8/src/guarded_lattice_pruning/torch_backend.py).

## Desktop results

The same virtual environment reported Python 3.14.4, PyTorch `2.16.0+cu132`, CUDA build 13.2 and an NVIDIA GeForce RTX 4070 Ti. Each line below comes from a separate invocation of `unittest`. Both patterns selected the same 13 methods at this revision.

| Requested device | Discovery pattern | Passed | Failures, errors or skips | Suite time |
|---|---|---:|---:|---:|
| `cpu` | `test_torch_moments.py` | 13 | 0 | 0.191 s |
| `cpu` | `test_*.py` | 13 | 0 | 0.191 s |
| `cuda:0` | `test_torch_moments.py` | 13 | 0 | 0.465 s |
| `cuda:0` | `test_*.py` | 13 | 0 | 0.440 s |

PyTorch warned at import that NumPy was unavailable. All four runs finished with `OK`. The timing includes test setup and validation. These small unit tests cannot establish a CPU or GPU performance advantage.

## What passed

- [Fixtures D and E](../../tasks/fixtures.md) checked mean outer products over 7 and 14 valid rows. On each device the tests compared against the same reference values with relative tolerance `1e-9` and absolute tolerance `1e-11`. They checked the FP64 result and its recorded device against the requested target.
- The streaming tests covered an iterator that reuses its buffer, masked nonfinite padding, a fully masked batch, CPU staging for CUDA and FP64 products under autocast.
- Validation covered empty input, shapes, invalid damping, nonfinite data, overflow, precision and device mismatch. One negative test simulated unavailable CUDA to check refusal of silent CPU fallback. The moment comparisons used actual tensors on the selected device.
- Memory tests checked rejection before allocation or conversion and smaller tiles without dropped rows. These checks do not measure peak device memory.

## Reproduction

From the repository root at the tested commit, with the appropriate PyTorch environment active, run the focused and full discovery commands for each target.

```sh
for device in cpu cuda:0; do
    for pattern in test_torch_moments.py 'test_*.py'; do
        echo "=== $device $pattern ==="
        GLP_TEST_DEVICE="$device" PYTHONPATH=src python -B -P -m unittest discover \
            -s tests_optional/torch -p "$pattern" -v
    done
done
```

Separately, standard-library discovery at the same revision passed all 193 tests on CPython 3.12.16 and 3.13.5 with site packages disabled and no skips. These runs did not import PyTorch.

## Scope

This record covers streamed calibration. Reconstruction, end-to-end optimization, model quality and speed require separate tests. The desktop log gives functional evidence. It does not authenticate installed artifacts or native libraries, or change the [GPU-02 environment review](../gpu-02/README.md).

This development merge counts the desktop run for GPU-03 only. The scope is limited to the tested revision. Release and subsequent environment reviews remain separate.
