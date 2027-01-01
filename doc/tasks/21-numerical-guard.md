# GLP-21 · Guard a numerical window challenger

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Compose GLP-19 and GLP-20 with a bounded numerical version of the [conditional windows](../04-filtration-candidates.md#preserve-the-original-geometry-locally). Keep windows at eight groups or fewer. Work with stable factorizations and log costs. Preserve global original IDs and distinguish restricted windows from a global flag. On unresolved ordering use the static window and record why. Evaluate the full curves on the same moment.

Implement a numerical comparison policy separate from the exact public guards. Reuse a single loss for identical masks. Recheck ambiguous gains by direct fitting, veto unresolved choices and rerun selection or return static. Audit coefficients after conversion to the export dtype. Keep a numerical result distinct from a certified inequality.

## Acceptance checks

- Match unambiguous exact decisions on A, both C signs, E, F and G. Check an identical-mask tie, a distinct near-tie, a singular window, a failed full baseline and a cast that reverses a gain. No silent objective changes.
- Test selected path nesting, agreement with direct fits and fallback reporting on every rank. Failure of the baseline must prevent a guarded claim.
- Test static-only mode and matched window swaps using the same evaluator. Keep a record of source order, local fallback, observed residuals and any post-cast vetoes.

## Verify and hand off

Use the reviewed numerical profile. Run the standard-library suite separately. Add `tests_optional/numerical/test_numerical_guard.py`.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/numerical -p 'test_numerical_guard.py' -v
```

Record the actual outcome under GLP-21 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
