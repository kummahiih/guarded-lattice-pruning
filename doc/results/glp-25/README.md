# GLP-25 · Offline rehearsal

**All three desktop tests passed twice** at [`2877c0c`](https://github.com/kummahiih/guarded-lattice-pruning/commit/2877c0c30060f75f768c7d6a8005970837886240). The contributor reported no skips and nine successful offline reloads per run. The two suite durations, 18.242 s and 18.254 s, include setup, serialization and subprocess launches. They cannot establish inference speed.

## Desktop results

The [generated two-block BERT tests](../../../tests_optional/models/test_minilm_trial.py) used invented token IDs. All seven deletion requests rounded to the same retained width of eight. Each run reloaded the original and eight smaller exports in fresh stock processes. All 39 tensors loaded each time. The eight reduced cases covered static, raw and guarded window and reversal orders, and recomputed greedy. Both runs reported identical counts and file sizes.

| Measurement | Original | Each reduced export | Saved |
|---|---:|---:|---:|
| FFN width per block | 12 | 8 | 4 |
| Parameters | 1,720 | 1,584 | 136 (7.91%) |
| Safetensors bytes | 10,720 | 10,176 | 544 |
| Configuration bytes | 218 | 217 | 1 |
| Total file bytes | 10,938 | 10,393 | 545 (4.98%) |

Each removed channel saves eight producer weights, one bias and eight consumer weights. Removing four channels in both blocks eliminates 136 FP32 parameters. The other two tests confirmed that a failed reload stops scoring and that the runner rejects overlapping input IDs before fitting.

## Reproduce the desktop check

Use the same Python environment that passed the [GLP-23 BERT tests](../glp-23/README.md). Run from the repository root.

```sh
git log -1 --oneline
GLP25_LOCAL_DEV=1 PYTHONPATH=src python3 -B -m unittest discover \
  -s tests_optional/models -p 'test_minilm_trial.py' -v
```

The flag only enables the synthetic CPU fixture. The transcripts identify the revision but omit installed package versions.

## Worker checks

The worker passed all 358 standard-library tests and all 68 numerical tests without skips using CPython 3.12.16 and NumPy 2.3.5. The default model suite stopped at the GLP-22 hold. The desktop mode reached the missing Torch import on the worker. Both ran zero model tests. No pretrained inputs were acquired or measured.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_*.py' -v
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/numerical -p 'test_*.py' -v
```

The [comparison loop](../../../src/guarded_lattice_pruning/minilm_trial.py) keeps final inputs away from fitting and stops on a failed reload. Numerical tests exercise the guard on a stored FP32 reversal at rank five, check all eight reduced orders against direct validation residuals, and preserve a raw regression. Retrieval tests use invented scores and paired query resampling. Timing and coverage tests use artificial traces, including incomplete reports and regressions.

## Outstanding experiment

The [frozen protocol](../glp-24/README.md) still requires reviewed inputs, a reviewed execution environment and authorization for the specific experiment. The production loader, isolated timing runs and measured report remain outstanding. All seven full-size widths are unmeasured. There are no pretrained quality, memory or speed results, and GLP-25 remains open.
