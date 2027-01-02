# GLP-25 · Offline rehearsal

**Development only.** The worker passed all 358 standard-library tests and all 68 numerical tests without skips using CPython 3.12.16 and NumPy 2.3.5. The default model suite stopped at the GLP-22 hold. The desktop mode reached the missing Torch import on the worker. Both ran zero model tests. No pretrained inputs were acquired or measured.

## Desktop check

Use the same Python environment that passed the [GLP-23 BERT tests](../glp-23/README.md). Run from the repository root.

```sh
git log -1 --oneline
GLP25_LOCAL_DEV=1 PYTHONPATH=src python3 -B -m unittest discover \
  -s tests_optional/models -p 'test_minilm_trial.py' -v
```

The [three tests](../../../tests_optional/models/test_minilm_trial.py) use the generated two-block BERT, invented token IDs and fresh offline stock reloads. All seven requests map to width 8 for this width-12 fixture. Expect nine successful reloads across the original, seven comparison arms and recomputed greedy. The other tests inject a reload failure and an overlapping query. Keep the revision and the full command output, including any traceback. This flag only enables the synthetic fixture.

## Worker checks

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_*.py' -v
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/numerical -p 'test_*.py' -v
```

The [comparison loop](../../../src/guarded_lattice_pruning/minilm_trial.py) keeps final inputs away from fitting and stops on a failed reload. Numerical tests exercise the guard on a stored FP32 reversal at rank five, check all eight reduced orders against direct validation residuals, and preserve a raw regression. Retrieval tests use invented scores and paired query resampling. Timing and coverage tests use artificial traces, including incomplete reports and regressions.

## Outstanding experiment

The [frozen protocol](../glp-24/README.md) still requires reviewed inputs, a reviewed execution environment and authorization for the specific experiment. The production loader, isolated timing runs and measured report remain outstanding. All seven full-size widths are unmeasured. There are no pretrained quality, memory or speed results, and GLP-25 remains open.
