# GPU-11 · CPU and CUDA parity

**Desktop evidence pending.** The worker has no PyTorch installation or NVIDIA device. Discovery stopped at the PyTorch import. There are no measured deviations, device counts or allocator peaks yet.

## Reproduce

Run from the repository root at the revision under test on the [designated desktop](../gpu-02/desktop.md). Use its PyTorch `2.16.0+cu132` environment for both devices. The CUDA checks require a working device trace through CUPTI. Keep the revision, version and device line, test summaries and both `GPU-11` measurements for each run. Omit local paths and raw traces.

```sh
(
  set -e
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

The [six checks](../../../tests_optional/cuda/test_cuda_optimizer.py) currently form the entire CUDA suite. A skip, missing operation, misplaced intermediate, absent device activity or unexpected fallback fails validation. The separate PyTorch suite must also pass on both devices without skips.

## Expected decisions and comparisons

- Fixture A compares static planning with a supplied order. Segment keeps static. Two-pass takes the challenger at rank two. Fixture G checks two conditioned windows. Fixture E checks five greedy decisions with scheduled rebuilds at ranks three and five.
- A tied gain of zero at rank two must replay the FP32 curves in FP64. Both policies must veto that switch. All other cases require no veto, promotion or fallback. Orders, sources and retained IDs must agree exactly across devices and policies.
- The streamed layer has 128 inputs, 32 outputs and 64 noncontiguous pairs. Ten tiles cover 256 valid and two padded rows. The raw mean outer product is `I + J/128`, where every entry of `J` is one. Damping adds `I/16`. With `k` retained inputs the optimal correction to each retained coefficient is the sum of that output's deleted weights divided by `136 + k`. This gives independent checks on the joint scores, both curves and fits. The reversed challenger must lose. A separate one-byte cap must reject before factorization.
- Maximum absolute deviations cover all ordered losses, raw and damped errors, coefficients and padded forward outputs. `fp64` and `fp32` compare CPU with CUDA. `fp32_vs_fp64` compares policies on each device and takes the larger deviation. Relative and absolute tolerances are `1e-9` and `1e-11` for FP64, `1e-5` and `1e-7` for FP32 curves and comparisons across storage precisions. Only the moderate FP32 run casts the fitted coefficients. Both policies solve in FP64.

## Measurement boundary

After warming the CUDA solver, [the trace](../../../tests_optional/cuda/_cuda_evidence.py) covers FP64 input staging, streamed calibration, planning and return of actual CPU weights and biases at deletion ranks 0, 17, 48 and 64. Forward and residual checks run outside the trace. Input and fit byte counts describe those payloads. Device copy counts include internal transfers. Synchronization counts include the final barrier and may include profiler calls.

The starting allocation and peak allocated and reserved bytes come from the PyTorch CUDA allocator. They exclude untracked process memory and can include cached blocks. These bounded functional checks establish no speedup or desktop-scale memory limit.
