# GLP-19 · Desktop FP64 results

The contributor reported **15 passes, zero failures, zero errors and zero skips** in 0.077 seconds on Linux x86-64 with CPython 3.14.4 and NumPy 2.6.0. The virtual environment initially lacked NumPy. Discovery succeeded after installation of the CPython 3.14 wheel from the [requirements file](https://github.com/kummahiih/guarded-lattice-pruning/blob/74349c277a68f3638a02e7245c3b1450e99d55fd/requirements.txt).

The [PR #28](https://github.com/kummahiih/guarded-lattice-pruning/pull/28) source used for comparison is [`74349c2`](https://github.com/kummahiih/guarded-lattice-pruning/blob/74349c277a68f3638a02e7245c3b1450e99d55fd/tests_optional/numerical/test_fp64_refit.py). The implementation and tests are unchanged from `28b99cb`. The console output did not include a Git revision.

## Accuracy against exact refits

The test covered 90 masks with damping 0 and 1/4, for 180 fits. Cases included A, B with both singleton and grouped deletions, both signs of C, E, a zero-weight regressor and a two-output layer. The test compares the retained column IDs exactly. For each numerical value it allows an absolute error of `1e-11 + 1e-9 * abs(reference)`.

| Quantity | Maximum absolute error | Maximum relative error on nonzero references |
|---|---:|---:|
| Fitted coefficients | 8.88178e-16 | 5.51361e-16 |
| Raw loss | 2.84217e-14 | 3.64788e-16 |
| Optimized loss | 2.84217e-14 | 3.64788e-16 |

The suite also checked uneven partitions and forward error on D and E, FP32 widening before multiplication, reuse of a batch buffer, explicit damping, and rejection of unreliable inputs or stored solutions.

## Scope of the run

The contributor ran full numerical discovery from the repository root.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/numerical -p 'test_*.py' -v
```

The only matching file was `test_fp64_refit.py`. The 15 names in the transcript match every test in that file. This single run counts for GLP-19 development. There was no separate focused invocation in the log.

At [`98d9f0a`](https://github.com/kummahiih/guarded-lattice-pruning/commit/98d9f0a64c9020130fb7a102977fa48cde73f84a), the numerical implementation and tests were unchanged from `74349c2`. All 253 standard-library tests passed separately with site packages disabled and no skips. The [CPU profile review](../glp-18/README.md) remains open. This result grants no approval for releases or later tasks.
