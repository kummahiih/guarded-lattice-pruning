# Architecture and proposed API

[GLP design plans](README.md) · Phase 0 · 1 January 2027

Use Python for orchestration, immutable records and deterministic guards. Use standard-library fractions for small oracles and NumPy for reference linear algebra. Add a narrow optional PyTorch backend for batched Cholesky, QR, triangular solves and resident device tensors. NumPy’s [general solve](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html) can refactor a triangular system. Do not promise triangular operation counts for naive repeated NumPy calls. Avoid SciPy initially. Compare actual kernels before accepting another native dependency.

## Proposed public workflow

Illustrative pseudocode only. All data paths are previously approved local manifests. Acquisition is outside the runtime. Inspection rejects an unsupported architecture before collecting activations.

```text
model = hf.open_verified(local_manifest, offline = true)
sites = glp.inspect(model, target = "ffn_intermediate")
budgets = sites.feasible([10, 20, 30, 40, 50, 60, 75], align = 8)
for site, moment in glp.calibrate(model, sites, calibration_stream)
    problem = glp.problem(site, moment, groups, bias = fixed, damping = policy)
    orders = glp.propose(problem, [static, conditional_windows(8), greedy])
    curves = glp.compare(problem, orders, all_ranks = true)
    path = glp.select(curves, baseline = static, challenger = windows,
                      guard = two_pass)
    record(path, curves, problem.digest, numerical_checks)
for budget in budgets
    reduced = glp.reconstruct(model, paths, budget, moment_store)
    hf.export_verified(reduced, new_directory, reload_and_compare = true)
    evaluate(reloaded_model, validation_stream)
freeze configuration and selected budget using validation and resource targets
evaluate frozen exports on sealed final data
```

`moment_store` denotes retained statistics or a declared replay plan. An alternative is to materialize all requested fits per layer, discard the moment, then stream one export at a time. Never keep $B$ full replicas by default.

## Suggested layout under `src/guarded_lattice_pruning/`

| Unit | Contract |
|---|---|
| `geometry.py`, `calibration.py` | Group IDs, moments, weights, dtype, design and objective identity |
| `candidates/` | Only orders or masks, scope, cost estimates and optional witnesses |
| `curves.py`, `guards.py` | Recompute trusted losses, then select using no framework state |
| `reconstruction.py`, `models/` | Fit survivors and apply a validated surgery plan to a clean copy |
| `security.py`, `evaluation/` | Offline input and export constraints, independent metrics and benchmark records |

Keep `doc/`, `tests/`, `benchmarks/`, `security/` and `.github/workflows/` outside the package. Store proposed dependency locks and review decisions under `security/`. Plugins are explicit trusted callables only. Avoid auto-discovery, side effects on import and a backend abstraction beyond the measured tensor operations. C++, Go and JavaScript would add distribution or binding costs. Require a profile, an equivalent reference and an end-to-end gain before reconsidering native code.

---

[Previous · Time and memory estimates](07-complexity.md) · [Plan index](README.md) · [Next · Hugging Face models and physical compression](09-models-and-export.md)
