# GLP-20 · FP64 group scores and loss curves

The [NumPy backend](../../../src/guarded_lattice_pruning/numpy_backend.py) accepts a raw, uncentered moment. Pass the same explicit `damping` to each call to compare on the same objective. The default is zero.

```python
from guarded_lattice_pruning import numpy_backend as fp64

W = [[1, 1, 1]]
H = [[4, 0, 5], [0, 3, 0], [5, 0, 9]]
groups = ((0,), (1,), (2,))
static = fp64.shared_static_order(W, H, groups)
baseline, proposed = fp64.sweep_orders(
    W, H, groups, (static.order, (0, 1, 2)), budgets=(2,)
)
print(baseline.losses, proposed.losses)
print(proposed.fits[2].retained, proposed.fits[2].weights)
```

In [fixture A](../../tasks/fixtures.md), the exact rank-two losses are 23 and 38/9. The proposed order retains column 2 with coefficient 14/9. For a single order use `sweep_losses(W, H, groups, order, budgets)`. Omitting budgets returns the entire optimized curve and no weights. Duplicate orders share one result. Each requested fit reports the raw and optimized losses of its stored coefficients in original column order.

## Computation and limits

Let $d$ be the number of inputs, $m$ the output count, $b$ the group width and $n=d/b$. Each pass factors the effective moment $H_0+\eta I$ once by Cholesky.

| Pass | Work | Arithmetic cost |
|---|---|---|
| Static scoring | Solve for tiles of identity columns. For each group $J$, form only its precision block from $(L^{-1}E_J)^T(L^{-1}E_J)$. Use one small Cholesky per block for $1<b<d$, scalar division for singletons and full energy for a single group. | $O(d^3+n b^3+m d b)$, plus sorting |
| Each distinct order | Reverse whole groups, permute both matrices, form $WL$ and sum squared column energies from the deleted end. | $O(d^3+m d^2)$ |
| Each requested rank | Solve the retained adjustment with the leading triangle and its transpose, then check the stored fit against the normal equations and padded residual. Endpoints need no solve. | $O(m d^2)$ including the objective audit |

Two triangular comparison solves estimate a lower bound on the smallest eigenvalue. If this cannot establish raw rank and conditioning after accounting for damping, the direct evaluator's spectrum check adds a cubic operation. The audit flags this as `spectrum_check`. Invalid pivots, failed residual checks and nonfinite energies raise an error. Close scores retain their measured values and use original group IDs within reported uncertainty bands. Inspect `audit.uncertain_groups` and `audit.uncertain_ranks` and use `refit` to check a deletion mask directly.

The default `max_workspace_bytes` is 1 GiB. Before factorization, the [planner](../../../src/guarded_lattice_pruning/_fp64_plan.py) budgets eight square buffers, ten weight-sized buffers and vector scratch for one active pass. It adds results for every distinct order, including $(m+1)(d-br)$ numeric slots per requested rank $r$ for coefficients and IDs. The estimate covers array payloads. Allow separately for caller storage, input conversion, Python objects and native library scratch. Actual process memory can exceed the planned payload.

## Evidence

All four [planning tests](../../../tests/test_fp64_plan.py) passed, covering tiling, repeated orders and budgets, invalid requests and memory limits. Full standard-library discovery passed 259 tests without skips. An independent rational LDLᵀ calculation matched direct exact refits for 110 group scores and 2,808 prefix fits across 520 curves, with damping 0 and 1/4. This checks the algebra only.

At `c39e612`, all 14 [curve tests](../../../tests_optional/numerical/test_fp64_curves.py) and all 29 numerical tests passed with no skips on the worker. The requested run used CPython 3.12.16 and the installed NumPy 2.3.5. The [requirements file](../../../requirements.txt) pins NumPy 2.6.0. These results cover GLP-20 development only. The [CPU profile review](../glp-18/README.md) remains open.

Across 94 group scores and 234 prefix fits on 52 curves, all comparisons passed with relative tolerance `1e-9` and absolute tolerance `1e-11`. Group order and retained column IDs matched exactly.

| Comparison | Maximum absolute error |
|---|---:|
| Group scores against exact deletions | 5.68e-14 |
| Prefix losses against [direct FP64 refits](../glp-19/README.md) | 8.53e-14 |
| Fitted coefficients against direct refits | 8.88e-16 |
| Stored raw and optimized losses against direct refits | 7.11e-15 |

Instrumentation confirmed one full Cholesky factor per static pass and one per distinct order on the well-conditioned test layer. Only requested ranks triggered reconstruction. These checks establish neither a proof nor a measured speedup.
