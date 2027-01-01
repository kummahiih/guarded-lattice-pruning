# GLP-15 · Exact pruning comparisons

**Shared static matched every direct score, order, loss and requested fit.** It needed one full refit for a midpoint request at all three matrix sizes. Greedy improved the most ranks in these fixed examples and used 301 refits at 24 groups. Conditional windows produced one matrix win, which an adjacent swap also found.

## Reproduce

From the repository root with the standard library only, run the [comparison](../../../tools/reference_comparison.py) and the separate [CPU profile](../../../tools/profile_reference.py).

```sh
PYTHONPATH=src python3 -B -S -m tools.reference_comparison
PYTHONPATH=src python3 -B -S -m tools.reference_comparison --gains
PYTHONPATH=src python3 -B -S -m tools.profile_reference
```

The first command emits JSON lines with full curves, orders, gains, budgets, fallback reasons and network checks. Fractions are strings and undefined ratios are null. The second reproduces [the exact gains at every distinct mask](gains.csv). The profile checks direct parity before timing. The [test suite](../../tasks/README.md#running-the-tests) includes [metric and call-count checks](../../../tests/test_reference_metrics.py) and has no timing thresholds.

## Which masks improved?

Each challenger faced the same static baseline alone. Gain is static loss minus challenger loss on the original moment. Count each case and rank once per challenger when the deleted **sets** differ. Acceptance divides selected distinct masks by distinct masks. Reachability and strict selection divide by raw strict wins. The runner checks containment from both ends of the safe paths independently of the guards. Mean guarded gain includes zeros from rank zero through complete deletion.

| Inputs | Challenger | Distinct | Strict wins | Reachable wins | Ties | Segment wins | Two-pass wins |
|---|---|---:|---:|---:|---:|---:|---:|
| A–G | Global | 10 | 5 | 5 | 0 | 2 | 5 |
| A–G | Greedy | 7 | 7 | 7 | 0 | 7 | 7 |
| A–G | Window | 9 | 4 | 4 | 0 | 1 | 4 |
| A–G | Swap | 13 | 1 | 1 | 3 | 1 | 1 |
| Matrices | Global | 5 | 0 | 0 | 0 | 0 | 0 |
| Matrices | Greedy | 14 | 14 | 14 | 0 | 14 | 14 |
| Matrices | Window | 6 | 1 | 1 | 0 | 1 | 1 |
| Matrices | Swap | 20 | 5 | 5 | 0 | 5 | 5 |

The nine [fixture cases](../../tasks/fixtures.md) include both signs of C and both G cases. They requested and realized every rank. Static windows start at rank zero with three groups for A–F, two for G and four for the matrices. The control swaps adjacent pairs within those same blocks, leaving odd tails alone. Both guards chose all three distinct ties. F and the 24-group matrix exceeded the global cap and fell back to static. No local window fell back.

- **A and F.** At rank two, two-pass reached 38/9 versus 23 for segment with A’s flag and F’s supplied window order. A’s winning pair refines a flag edge. In the separate dead-end test, the only strict win could not reach a safe pair, so neither guard accepted it.
- **C and E.** Flipping C’s sign changed the rank-two flag loss from 2 to 6 against static 50/21. On E, greedy beat the global flag at rank two (10 versus 79/4) and lost at rank three (335/16 versus 20). Both guards preserved those results. E’s three-group windows reproduced static.
- **Matrices.** The 24/8 window won only at rank three. At the requested midpoints, windows and swaps always rejoined static by construction. Only greedy on 24/24 improved a midpoint after guarding. The 24/8 raw global flag made its midpoint worse.

## Preparation cost

The [archived two-output construction](../reference-mvp/diagnostics/glp_measure.py) uses interleaved groups. At width/groups 8/8, 24/8 and 24/24 the requested and realized deletions were 4, 4 and 12 groups, leaving 4, 12 and 12 columns. Timings include proposal generation, full scoring, two-pass selection for challengers and one final fit. They exclude input construction, parity checks and instrumentation.

Both [runs](profile.log) used CPython 3.12.16 on a shared Linux 6.18.64 x86-64 worker reporting AMD EPYC 9V74. Each timing cell gives **run 1 median / run 2 median (overall min–max)** across three warm wall-clock samples per run. Matrix times are milliseconds per plan. Each count cell gives **full refits / sweeps / flag calls / subset determinants** from a separate cProfile warmup by code object. Counts matched across runs and both eight-group widths.

| Method | 8/8 ms | 24/8 ms | 24/24 ms | 8 groups, calls | 24 groups, calls |
|---|---:|---:|---:|---:|---:|
| Direct static | 16.7 / 43.5 (16.5–44.5) | 328.2 / 350.3 (264.4–597.6) | 786.4 / 832.7 (735.3–943.5) | 18/0/0/0 | 50/0/0/0 |
| Shared static | 3.8 / 8.3 (3.7–9.4) | 81.3 / 56.6 (53.9–86.6) | 83.2 / 92.9 (81.7–186.2) | 1/1/0/0 | 1/1/0/0 |
| Global default | 20.2 / 23.4 (15.4–57.7) | 556.2 / 485.9 (452.3–595.1) | 91.3 / 91.6 (78.0–137.4) | 1/2/1/255 | 1/1/1/0 |
| Greedy | 38.6 / 40.4 (38.0–41.7) | 723.0 / 655.4 (644.9–799.0) | 4992.3 / 6778.4 (4878.4–7720.9) | 37/2/0/0 | 301/2/0/0 |
| Window | 8.3 / 6.9 (6.8–8.5) | 148.7 / 179.6 (146.9–407.5) | 155.7 / 169.4 (154.2–213.5) | 1/2/2/30 | 1/2/6/90 |
| Swap | 7.1 / 7.4 (7.0–8.4) | 132.8 / 141.5 (113.2–238.2) | 131.1 / 162.1 (122.2–175.1) | 1/2/0/0 | 1/2/0/0 |

The 24-group default made one unsuccessful global flag call and evaluated zero subsets. Its time measures **static fallback**. Greedy spent 300 refits generating its order before the final fit. Window and swap preparation each include a static ordering pass in addition to the planner’s own scoring.

## Smaller executable networks

The [D and E checks](../../../tools/reference_networks.py) stream seven and fourteen rows respectively. Preparation includes calibration, planning and physical construction, with budget zero for the original. Each sample averages five builds or fifty passes over the rows. Forward time uses the already built network. Shapes are producer and consumer matrices, with biases excluded from weight counts.

| Network | Shapes | Weights | Calibration MSE | Build ms | Forward µs/row |
|---|---|---:|---:|---:|---:|
| D original | 3×3, 1×3 | 12 | 0 | 0.71 / 0.81 (0.63–0.84) | 30.6 / 39.1 (30.5–43.4) |
| D static | 1×3, 1×1 | 4 | 23/7 | 0.63 / 0.79 (0.59–0.81) | 15.1 / 24.9 (14.9–30.5) |
| D two-pass | 1×3, 1×1 | 4 | 38/63 | 0.84 / 1.05 (0.84–1.23) | 15.4 / 20.4 (14.9–20.8) |
| E original | 5×5, 1×5 | 30 | 0 | 3.87 / 2.67 (2.01–4.10) | 118.2 / 77.9 (73.4–147.0) |
| E static | 2×5, 1×2 | 12 | 103/56 | 3.89 / 2.43 (2.39–4.14) | 50.9 / 38.0 (35.5–52.1) |
| E two-pass | 2×5, 1×2 | 12 | 10/7 | 4.71 / 6.05 (4.31–13.34) | 39.9 / 114.4 (39.2–214.1) |

On D’s off-calibration input (0, 2, 0), the original and static networks returned 7 while two-pass returned 5. Squared error rose from 0 to 4, reversing the calibration preference. E’s compact two-pass forward median was faster than the original in one run and slower in the other. Shared scheduling, tiny Python fraction workloads and correlated, hand-built examples limit interpretation. These results establish neither a deployment speedup nor pretrained or held-out quality.
