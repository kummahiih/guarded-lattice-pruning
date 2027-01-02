# GPU-12 · CPU versus CUDA optimization

**Awaiting desktop measurements.** This worker has no PyTorch installation or NVIDIA device. The reporting tests and memory estimates provide no crossover or performance result.

## Clean run

Use the [designated desktop](../gpu-02/desktop.md) with its `env` interpreter and PyTorch `2.16.0+cu132`. Use a clean checkout of the revision under test. Stop other compute jobs, keep the same power settings and leave the desktop idle. Run once from the repository root in Bash. Keep the four test summaries and the JSON Lines log outside Git.

```bash
(
  set -e -o pipefail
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
