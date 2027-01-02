# GPU-12 · CPU versus CUDA optimization

**CUDA won 17 of 18 warmed comparisons and all 12 with fitted outputs.** On the first optimizer call, CPU won all 12 comparisons at 768 and 1,536 inputs. CUDA won all six at 4,096. The first call starts after process and fixture setup. These crossovers apply to the tested shapes, thread count and machine.

The contributor ran [`01ce9fb`](https://github.com/kummahiih/guarded-lattice-pruning/commit/01ce9fb8c29b66e238f3578061fcce4a032ccb41) from [PR #49](https://github.com/kummahiih/guarded-lattice-pruning/pull/49) on 2 January 2027. The [designated desktop](../gpu-02/desktop.md) reported Python 3.14.4, PyTorch `2.16.0+cu132`, CUDA 13.2 and an NVIDIA GeForce RTX 4070 Ti. The CPU baseline used four compute threads and one interop thread. The log did not identify the CPU model.

## Warm wall time

Times are medians in milliseconds. For each warm pair we divided CPU wall time by CUDA wall time, then took the median of those three ratios. Values above one favor CUDA. The [measurement record](measurements.json) preserves every first-call and warmed sample, CUDA event interval, stage breakdown, error and memory reading. Three warm pairs per case are too few to report p95.

| Inputs × outputs | Exports | FP64 CPU | FP64 CUDA | FP64 ratio | Audited FP32 CPU | Audited FP32 CUDA | FP32 ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| 768 × 192 | No fit | 16.90 | 18.69 | 0.90× | 10.26 | 7.92 | 1.35× |
| 768 × 192 | One fit | 46.75 | 39.45 | 1.20× | 36.18 | 24.01 | 1.50× |
| 768 × 192 | Two fits | 59.10 | 49.64 | 1.19× | 48.05 | 35.69 | 1.34× |
| 1,536 × 384 | No fit | 100.58 | 50.24 | 2.00× | 53.85 | 14.69 | 3.84× |
| 1,536 × 384 | One fit | 271.40 | 105.93 | 2.55× | 200.29 | 65.33 | 3.07× |
| 1,536 × 384 | Two fits | 345.85 | 139.04 | 2.48× | 274.62 | 89.66 | 3.06× |
| 4,096 × 1,024 | No fit | 1,306.40 | 457.23 | 2.85× | 843.53 | 94.21 | 8.92× |
| 4,096 × 1,024 | One fit | 3,292.64 | 1,125.78 | 2.93× | 2,672.89 | 651.51 | 4.10× |
| 4,096 × 1,024 | Two fits | 4,291.55 | 1,444.50 | 2.97× | 3,687.85 | 993.20 | 3.71× |

The only warmed CPU win was FP64 with a supplied moment and no fit at 768 inputs. CPU won two of those three pairs. CUDA won all three at 1,536 inputs. The other five combinations of workload and precision favored CUDA at every measured width. Overall, CUDA won 52 of 54 warm pairs.

For a one-off optimization, first-call costs can change the choice. At 1,536 inputs with two fits in audited FP32, the first call took 289 ms on CPU and 421 ms on CUDA. After warm-up the medians were 275 ms and 90 ms respectively. At 4,096 inputs CUDA was already ahead on the first call, taking 1.32 s against 3.73 s on CPU.

At 4,096 inputs, audited FP32 reached **8.92×** for grouped scoring and a static loss curve with the moment supplied. The end-to-end ratios were **4.10×** for one fit and **3.71×** for two. The separate two-fit CUDA diagnostic spent 572 ms reconstructing outputs and 266 ms calibrating, compared with 27 ms scoring. Both policies still solve for coefficients in FP64.

## Quality, resources and limits

- All 18 cases met the analytic checks for orders, losses and requested fits. The two-pass guard rejected the proposed swap in every streamed case. There were no FP32 replays, unexpected fallbacks or failed cases. Maximum relative curve errors were `1.665e-14` for FP64 and `6.075e-7` for audited FP32. Across both policies, maximum relative errors were `1.935e-15` for raw losses and `1.987e-15` for optimized losses. Maximum absolute coefficient error was `7.938e-15`.
- Across measured shapes, PyTorch peaked at 716.17 MiB allocated and 866 MiB reserved. The largest independent process GPU snapshot was 1,114 MiB. Peak worker RSS was 2,261.24 MiB. Each worker reported zero storage bytes written.
- The 600-second budget had 459.0 seconds left. The time check declined 11,008 × 2,752 and 12,288 × 4,096 before allocation. Their projected durations were 3,318.2 and 4,615.5 seconds respectively. Neither shape has a measured runtime or peak.
- All six focused reporting tests passed. Full PyTorch discovery passed 115 tests on each device. Full CUDA discovery passed 12 tests including the six reporting checks. No skips were reported. Triton 3.9 warned that FP fusion defaulted to enabled with `TRITON_DEFAULT_FP_FUSION` unset. Separately, the worker passed all 375 standard-library tests.

## Clean run

Use the desktop's `env` interpreter and a clean checkout with the tested commit available. Stop other compute jobs, keep the same power settings and leave the desktop idle. Run once from the repository root in Bash. Keep the raw terminal transcript and JSON Lines log outside Git.

```bash
(
  set -e -o pipefail
  git switch --detach 01ce9fb8c29b66e238f3578061fcce4a032ccb41
  git rev-parse HEAD
  export PYTHONPATH=src
  py=./env/bin/python
  "$py" -B -P -m unittest discover -s tests_optional/cuda -p 'test_cuda_benchmark.py' -v
  for device in cpu cuda:0; do
    echo "=== torch $device ==="
    GLP_TEST_DEVICE="$device" "$py" -B -P -m unittest discover -s tests_optional/torch -f -q
  done
  "$py" -B -P -m unittest discover -s tests_optional/cuda -f -q
  log=$(mktemp --suffix=.jsonl)
  echo "Benchmark log $log"
  "$py" -B -P tools/benchmark_cuda.py | tee "$log"
)
```

[The runner](../../../tools/benchmark_cuda.py) uses a fresh process for each shape, workload and policy. Each runs the optimized PyTorch planner on CPU and CUDA 0 in the same interpreter, using four CPU threads and one interop thread. The [separate NumPy profile](../glp-18/README.md) remains under review. Workers run sequentially, keep one layer live and release fits after checking each call. There are no model downloads or saved tensors.

## Cases and limits

| Inputs × outputs | Admission |
|---|---|
| 768 × 192, 1,536 × 384, 4,096 × 1,024 | Check memory and the remaining time before each pair |
| 11,008 × 2,752, 12,288 × 4,096 | Also require a complete 4,096 sweep and time for 1.5 times its elapsed duration scaled by the cube of the width ratio |

The default wall budget is 600 seconds including startup and validation. A timeout during a trial fails it. A preflight refusal records a decline and reason without a timing. `--max-width 768` bounds a rehearsal. `--seconds` accepts up to 3,600. `--estimate` uses hypothetical free memory of 12 GiB on GPU and 20 GiB on host and runs no device code.

[Memory preflight](../../../src/guarded_lattice_pruning/_benchmark_memory.py) uses current device free memory and Linux `MemAvailable`. It allows 10 GiB GPU and 20 GiB host per worker and leaves at least 1 GiB GPU and 2 GiB host headroom. It prices both exports, solver scratch, context, allocator and host overhead before allocating the layer. Estimates cannot reserve memory.

## Matched inputs and quality

Each workload runs once per policy, FP64 and audited FP32. Both return FP64 coefficients. The [fixture](../../../src/guarded_lattice_pruning/_torch_benchmark.py) uses seed 1201, groups of 16, fixed bias, damping 1/16, 256-row calibration tiles and 256-column solve tiles. Exhaustive greedy is disabled. Signs are seeded and group norms increase geometrically. Unequal column norms in the second group change the conditional proposal while preserving group energy.

| Workload | Moment and planner | Export ranks |
|---|---|---|
| `score` | Supplied moment, grouped scores and static curve | None |
| `one` | Streamed calibration, size-two conditional windows, both curves and two-pass selection | Half the groups |
| `two` | Same as `one` | Quarter and half |

For width `d`, the streamed input has `d` independent scaled basis rows and one common row. Its full-rank raw mean outer product is `I + J/(64d)` with all-ones matrix `J`, matching the supplied moment. The static order is increasing group ID. The windows swap just the first two labels and the guard should retain static.

Every call checks the orders and retained IDs and compares full curves, raw and optimized losses and returned coefficients with independent formulas outside the clock. For deleted weights with row sums `s`, squared norm `E` and `k` retained inputs, set `t = s/(68d + k)`. Each retained column gains `t`. The optimized loss is `17/16 × (E + sᵀt)`. Subtract `(E + k × tᵀt)/16` for raw error. FP64 relative and absolute tolerances are `1e-9` and `1e-11`, and FP32 curve tolerances are `1e-5` and `1e-7`. A quality failure yields no speed ratio.

## Reading the log

- Each series starts with the first optimizer call after setup, then three warm samples by default. CPU goes first in the cold pair and the order alternates thereafter. Wall time runs from host input staging through usable CPU outputs, including calibration where requested and final CUDA synchronization. CUDA event intervals can include host submission and idle gaps.
- `median_ms` and `p95_ms` list CPU wall, CUDA wall and CUDA event times in that order. [Aggregation](../../../src/guarded_lattice_pruning/_benchmark_report.py) excludes cold calls. Nearest-rank p95 requires at least 20 warm pairs, configurable with `--repeats`. A median paired CPU/CUDA wall ratio above one favors CUDA. Short runs give descriptive comparisons only.
- `stages_ms` gives CPU then CUDA in header order from one separate synchronized diagnostic pass. Calibration includes host tile generation and staging. Transfers inside planning cover compact summaries and indices. Audit includes checking the raw moment and screening comparisons. Validation tracks extra refits. Unused stages are zero. Only the unprofiled wall times determine speed ratios.
- Error maxima cover both devices and include the diagnostic pass. Loss errors are relative with rank zero checked exactly. Weight errors are absolute. Replay counts list FP64 promotions by reason on CPU then CUDA, including diagnostics. At large widths the FP32 uncertainty band may exceed adjacent score gaps.
- Memory values are bytes. PyTorch peaks cover cold and warm trials. The independent `nvidia-smi` reading is a snapshot while diagnostic outputs remain live. RSS is the Linux worker high-water mark. `written_bytes` is worker storage I/O from `/proc/self/io`, excluding the parent log. Unavailable readings are null.

These measurements concern offline pruning and reconstruction only. They do not measure inference speed.
