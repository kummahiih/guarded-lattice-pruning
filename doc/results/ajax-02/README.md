# AJAX-02 · Synthetic gated MLP

The [FP64 implementation](../../../src/guarded_lattice_pruning/ajax_mlp.py) reduced the generated block from **96 to 48 weights**. On both CPU and CUDA, the compact residual output matched the full-width, zero-padded refit within the [test tolerances](../../../tests_optional/torch/test_ajax_mlp.py). No pretrained model or adapter was loaded.

## Desktop results

The contributor ran [`3250da1`](https://github.com/kummahiih/guarded-lattice-pruning/commit/3250da1181d070be9def0e420d4b0fbd689d61b0) from [PR #48](https://github.com/kummahiih/guarded-lattice-pruning/pull/48) on the [designated desktop](../gpu-02/desktop.md) with Python 3.14.4, PyTorch `2.16.0+cu132` and CUDA 13.2. All four runs passed with no reported skips.

| Device | Focused tests | Full PyTorch suite | Maximum absolute error against the original teacher |
|---|---:|---:|---:|
| CPU | 10 in 0.179 s | 125 in 0.642 s | 7.22562221747 |
| CUDA 0 · GeForce RTX 4070 Ti | 10 in 0.557 s | 125 in 2.213 s | 7.22562221747 |

Full discovery includes the focused tests. The full CUDA run warned that Triton 3.9 enables floating-point fusion when `TRITON_DEFAULT_FP_FUSION` is unset and that 3.10 will change this default. The suite completed successfully.

## What the fixture checks

- The gate and up projections both kept rows `(0, 3, 5, 7)` in original order. Refitting the down projection on those channels produced three 4 × 4 matrices. The residual output kept its shape of (2, 2, 4).
- The eight valid calibration rows gave a full-rank moment of the gated product. The undamped FP64 fit matched the analytical coefficients. The mean squared output-vector error on calibration rows matched 1.644060085704982.
- On four fresh tokens the compact and padded refits agreed at relative tolerance `1e-9` and absolute tolerance `1e-11`. The table compares each compact result to the original teacher. Matching printed errors alone do not quantify differences between devices.
- The tests also exercised no deletion, masked nonfinite padding, noncontiguous inputs, input preservation, invalid selections, singular moments and explicit device selection.

The worker passed all 371 standard-library tests at the tested revision with site packages disabled. A separate local integration check with `main` at `2fec204` passed all 375 standard-library tests. Neither run reported skips. The desktop supplied the PyTorch coverage.

## Reproduce

From the repository root at the tested revision, use the desktop interpreter and generated inputs only.

```sh
export PYTHONPATH=src
for device in cpu cuda:0; do
  for pattern in test_ajax_mlp.py 'test_*.py'; do
    GLP_TEST_DEVICE="$device" ./env/bin/python -B -P -m unittest discover \
      -s tests_optional/torch -p "$pattern" -q
  done
done
```
