# GLP-21 · Numerical window guard

In [fixture A](../../tasks/fixtures.md), the two-pass guard cuts rank-two loss from 23 to about 4.22. The segment guard keeps the static order. On E, both the two-group window proposal and matched adjacent swaps reduce rank-three loss from 25.75 to 20. These are calibration results for fixed layers. They provide no certified inequality or held-out quality estimate.

## Reading the result

The [NumPy example](../../../README.md#plan-with-numpy-on-cpu) uses the raw moment. An explicit shift applies to the whole calculation. The default `candidate="windows"` searches consecutive blocks of at most eight static groups. A forward Cholesky factor conditions each block on earlier deletions. The search adds log column norms to log Cholesky diagonals for each subset. Each window reaches the static deletion set at its boundary. This restricts the search to local refinements.

- `audit.windows` records each static and proposed block in original group IDs. Singular blocks, zero scales and unresolved orderings keep the static block with a reason. Independent identical contributions can be refined by label. Equal values after conditioning alone are insufficient to establish a tie.
- `audit.sources[r]` identifies the static or candidate mask at rank `r`. Both sweeps use the full layer. Identical masks share the static loss. The [comparison policy](../../../src/guarded_lattice_pruning/_numerical_guard.py) uses a pairwise absolute and relative margin with a conditioning-based floor. It refits both distinct masks directly for close comparisons, vetoes unresolved gains and checks reachability. Inspect `rechecked_ranks`, `recheck_residuals` and `vetoed_ranks` on the audit.
- `losses` covers the FP64 path. For each requested rank, `fits[r]` contains retained IDs, exported weights, raw and optimized losses of those weights and the original FP64 solve audit. `audit.stored_residuals` gives the maximum absolute normal-equation residual per export. `audit.stored_comparisons` records static and proposed losses at competing exports in the same dtype.
- An unreliable baseline raises an error. A failed challenger or an unresolved or reversed stored gain restores the entire static path. Check `fallback_reason` and `audit.export_veto_rank`. Only requested ranks are checked in the export dtype.

## Worker checks

The worker ran CPython 3.12.16 with NumPy 2.3.5. The [requirements file](../../../requirements.txt) pins 2.6.0. The run covers development only and the [CPU review](../glp-18/README.md) remains open. All 17 [focused tests](../../../tests_optional/numerical/test_numerical_guard.py), all 46 numerical tests and all 276 standard-library tests passed without skips.

All 160 window orders matched exact calculations across ten layers, widths 1–8 and damping 0 and 1/4. The tests compared every rank for both guards on A, both signs of C, E, F and both G cases. They also checked two outputs with interleaved pairs at damping 0 and 4. Across these 90 selected fits the largest absolute differences from direct refits were `5.68e-14` for loss and `4.44e-16` for coefficients. The largest FP64 equation residual was `7.11e-15`.

In the seven-column cast test, FP32 rounding dropped a correction of 1.25 to a coefficient of 33,554,432. The candidate loss at rank five rose from 4.62847 to 29.62847, above the stored baseline of 23.40625. The planner vetoed that export and restored every static fit, including a previous gain at rank two.
