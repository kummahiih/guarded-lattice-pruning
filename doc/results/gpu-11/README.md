# GPU-11 · CPU and CUDA parity

**All tested pruning decisions matched.** On 2 January 2027 the contributor ran [`d4c252e`](https://github.com/kummahiih/guarded-lattice-pruning/commit/d4c252e05aa346f10904ee2a910f49ae5cc1f89b) from [PR #45](https://github.com/kummahiih/guarded-lattice-pruning/pull/45) on the [designated desktop](../gpu-02/desktop.md). Both devices used Python 3.14.4 and PyTorch `2.16.0+cu132`. The CUDA runs reported CUDA 13.2 and an NVIDIA GeForce RTX 4070 Ti.

| Suite | Device | Passed | Suite time |
|---|---|---:|---:|
| Full PyTorch | CPU | 115 | 0.638 s |
| Full PyTorch | CUDA 0 | 115 | 2.198 s |
| Focused `test_cuda_optimizer.py` | CPU and CUDA 0 | 6 | 1.643 s |
| Full CUDA | CPU and CUDA 0 | 6 | 1.567 s |

All four runs finished with `OK` and no reported skips. The two CUDA discovery patterns ran the [same six tests](../../../tests_optional/cuda/test_cuda_optimizer.py) and produced identical measurements below. Full PyTorch discovery on CUDA warned that Triton 3.9 enabled fusion with `TRITON_DEFAULT_FP_FUSION` unset and that the default would change in 3.10. Separately, all 347 standard-library tests passed on the worker without skips.

## Numerical results

The table gives maximum absolute deviations across fixtures and ranks. The last column takes the larger of the two within-device comparisons.

| Quantity | CPU vs CUDA, FP64 | CPU vs CUDA, audited FP32 | Audited FP32 vs FP64 |
|---|---:|---:|---:|
| Ordered losses | 4.547473508864641e-12 | 9.765625e-4 | 1.1076927157773753e-3 |
| Raw error | 4.547473508864641e-13 | 4.547473508864641e-13 | 2.576962288003415e-7 |
| Optimized loss | 4.547473508864641e-13 | 1.7763568394002505e-15 | 2.6147972675971687e-12 |
| Exported coefficients | 8.881784197001252e-15 | 1.6653345369377348e-15 | 1.0217939339085547e-7 |
| Padded forward output | 5.3290705182007514e-14 | 1.4210854715202004e-14 | 6.577243070182703e-7 |

All values met the elementwise tolerances. The tests used relative and absolute tolerances of `1e-9` and `1e-11` for FP64, and `1e-5` and `1e-7` for FP32 curves and comparisons across storage precisions. Both policies solved for coefficients in FP64. Only the moderate FP32 case stored coefficients in FP32.

Orders, per-rank guard choices and retained IDs matched exactly across devices and policies.

- On fixture A the segment guard kept the static order. Two-pass used the challenger at rank two. Fixture G's two conditioned windows reproduced the static order. Fixture E accepted the greedy order after five decisions with scheduled rebuilds at ranks three and five.
- A deliberate tie at rank two triggered FP64 replay of the FP32 curves. Both policies rechecked the two masks, found a loss of 5 for each and vetoed the switch. No other rank required a recheck or veto. There were no window fallbacks, export vetoes or device fallbacks.
- The streamed layer rejected the reversed challenger. Independent formulas checked the joint scores, both curves and fitted coefficients. A separate one-byte cap caused rejection before factorization.

## CUDA evidence

The streamed layer used 128 inputs, 32 outputs and 64 noncontiguous pairs. Ten tiles covered 256 valid and two padded rows. The raw mean outer product was `I + J/128`, where every entry of `J` is one. Damping added `I/16`. With `k` retained inputs the optimal correction to each retained coefficient is the sum of that output's deleted weights divided by `136 + k`.

After solver warm-up, the [FP64 trace](../../../tests_optional/cuda/_cuda_evidence.py) covered host input staging, calibration, planning and the return of weights and biases at deletion ranks 0, 17, 48 and 64. The tests also checked operands and results inside dense operations on each device. Forward and residual checks ran outside the trace.

| Measurement | Per run |
|---|---:|
| CUDA kernels | 2,164 |
| Device copies | 239 |
| Synchronization calls | 103 |
| Host input payload | 297,474 bytes |
| Returned fit payload | 66,048 bytes |
| Starting allocation | 0 bytes |
| Peak allocated | 9,114,112 bytes |
| Peak reserved | 23,068,672 bytes |

Copies include internal transfers. Synchronization counts include the final barrier and may include profiler calls. The PyTorch allocator excludes memory it does not track, and reserved bytes can include cached blocks. These small functional checks and suite times cannot establish speedup or desktop-scale memory requirements.

## Reproduce

From the repository root with the tested commit available, use the desktop environment and a working CUPTI trace.

```sh
(
  set -e
  git switch --detach d4c252e05aa346f10904ee2a910f49ae5cc1f89b
  git rev-parse HEAD
  export PYTHONPATH=src
  for device in cpu cuda:0; do
    echo "=== torch $device ==="
    GLP_TEST_DEVICE="$device" ./env/bin/python -B -P -m unittest discover \
      -s tests_optional/torch -p 'test_*.py' -f -q
  done
  for pattern in test_cuda_optimizer.py 'test_*.py'; do
    echo "=== cuda $pattern ==="
    ./env/bin/python -B -P -m unittest discover \
      -s tests_optional/cuda -p "$pattern" -f -v
  done
)
```
