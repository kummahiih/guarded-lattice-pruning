# Guarded Lattice Pruning | Reference MVP validation

[Design index](../../README.md) · [Reproduction instructions](diagnostics/README.md) · [Raw logs](diagnostics/logs/)

**Recommendation** — Keep the exact implementation as a correctness reference. Add recomputed greedy as the next comparator. Optimize loss calculation first. A pretrained compression claim still needs a fresh, physically smaller model and a deployment benchmark.

Tested [kummahiih/guarded-lattice-pruning at 157f03c](https://github.com/kummahiih/guarded-lattice-pruning/tree/157f03c07fd108d4f7208d06c747198c5fbcf032). Source and test blobs matched the Git tree. All execution used the Python standard library in a separate workspace. The validation run left the library and its tests unchanged. No dependency installation, model downloads, training, or fresh MNIST inference took place.

## 1. What passed

| Check | Result | What it establishes |
|---|---:|---|
| [Repository unit tests](diagnostics/logs/suite.log) | 83 of 83, zero skips | The seven merged tasks pass together |
| [Executable documentation examples](diagnostics/logs/examples.log) | 11 of 11 | Planner and network examples execute |
| [Exhaustive comparison patterns](diagnostics/logs/patterns.log) | 7,199 of 7,199 | Both guards return the expected safe nested order under their distinct rules |
| [Raw-row projection and determinant checks](diagnostics/logs/oracle.log) | 348 mask–fixture combinations | Predictions and losses agree with independent projections. Scaled determinant minima and exposed masks agree at each rank |
| [Relabeling the five-channel witness](diagnostics/logs/oracle.log) | 120 of 120 | The winning physical mask at three deletions survives every permutation of group IDs |
| [Archived lattice proposals](diagnostics/logs/mnist.log) | 5 grouped fits and 1 scalar fit | Both guards reproduce the stored static order |

The pattern check enumerated output permutations as well as relative input orders. With one through five labels, the counts were 1, 4, 34, 424, and 6,736. The repository's 464 cases include the empty input and stop at four labels. Two-pass selected all 4,229 feasible distinct tied ranks. It beat the segment guard somewhere in 994 patterns. These counts describe the [comparison grid](https://github.com/kummahiih/guarded-lattice-pruning-lean/blob/866414764a239ce77de14ea8d86f237bea8d4f58/experiment/reachability.py). They carry no model-frequency interpretation.

The independent oracle orthogonalized **activation columns in sample space** using exact fractions. It checked fitted predictions and losses on every mask. Products of squared orthogonal lengths supplied determinant values. All chord inequalities supplied exposed ranks. Seven cases included two-output rational weights, noncontiguous width-two and width-four groups, and the full eight-group enumeration. The checks cover finite inputs under the exact positive-definite contract. No Lean replay or floating-point correctness claim is included.

## 2. Two executable compression tests

### The repository's three-channel example

The [seven calibration rows](https://github.com/kummahiih/guarded-lattice-pruning/blob/157f03c07fd108d4f7208d06c747198c5fbcf032/doc/tasks/fixtures.md) produced these results. Both compact networks execute with reduced dense shapes. Weight counts exclude biases.

| Model | Hidden width | Weights | Calibration MSE | Output on new input (0, 2, 0) | Median wall time per row |
|---|---:|---:|---:|---:|---:|
| Original | 3 | 12 | 0 | 7 | 42.69 µs |
| Static refit | 1 | 4 | 23/7 | 7 | 22.36 µs |
| Two-pass refit | 1 | 4 | 38/63 | 5 | 18.47 µs |

The guarded fit reduced calibration MSE by **81.6%** relative to static. The new input reverses the preference, with squared errors 4 and 0 respectively. One counterexample is enough to rule out an unconditional guarantee on unseen inputs.

The median paired speed ratios against the original were 1.98× for static and 2.05× for two-pass. The latter ranged from 1.52× to 4.34× across 18 interleaved timing blocks. The two compact models have the same dimensions. Their timing difference provides no basis for a lattice-specific speed claim. This is a tiny Python Fraction workload with single-row calls. It says little about tensor kernels or model serving.

### A five-channel test that separates greedy from the lattice

Greedy matched the selected two-pass losses in the original three-channel case and both four-channel sign cases. The additional test uses a deliberately favorable, fixed five-channel identity–ReLU network with output weights (1, 1, −1, 1, 1) and zero biases. The 14 nonnegative calibration rows are listed in the [projection checks](diagnostics/glp_oracle.py). Greedy chose each next deletion by minimizing the independent projection residual.

| Deleted channels | Static SSE | Recomputed greedy SSE | Both lattice guards SSE | Lowest tested SSE |
|---:|---:|---:|---:|---|
| 1 | 4 | 4 | 4 | Tie |
| 2 | 19.75 | 10 | 19.75 | Greedy |
| 3 | 25.75 | 20.9375 | 20 | Lattice guards |
| 4 | 26 | 26 | 26 | Tie |

SSE sums squared errors across rows. Divide by 14 for MSE. At three deletions, the exposed mask {0, 1, 2} wins by **22.3% over static** and **4.5% over greedy**. The callable network shrinks from 30 to 12 weights. Every group relabeling preserves this rank-three result. Greedy wins at the preceding budget, so neither method dominates the other here. This constructed example establishes that the distinction is observable. Its prevalence in trained networks is unknown.

## 3. What happened on archived MNIST results

The [archival replay](diagnostics/check_mnist.py) evaluated [the published experiment data](https://github.com/kummahiih/python-lattice-filtration-equations/tree/96629a2814bd37a6c89badbc0f76d4f5658d8205/paper/neural-pruning) using the merged GLP guards. The grouped study has five 4,096-image calibrations, 16 groups of 16 features and the same 10,000 test images. The guards used the orders and regularized calibration losses alone. Held-out metrics were excluded from mask selection. The following comparisons against static use **one challenger at a time**. Independent enumeration checked feasible complete paths.

| Challenger | Distinct masks vs static | Lower calibration error | Accepted by segment | Accepted by two-pass |
|---|---:|---:|---:|---:|
| Lattice order | 71 | 4 | 0 | 0 |
| Recomputed greedy | 37 | 34 | 19 | 19 |
| Weight magnitude | 60 | 0 | 0 | 0 |
| Uncompensated deletion score | 45 | 10 | 0 | 4 |

Counts are fold–rank comparisons. The last row uses the pre-refit error for ordering and the same refit as the others for evaluation. Challengers other than the lattice order are exploratory reanalyses of recorded results. The current planner has no greedy generator. The public guards can already consume those orders and loss curves.

### Why none of the lattice wins survived

- Among **36 distinct masks at reported exposed stages**, zero improved the calibration objective. All four improvements occurred among 35 distinct intermediate masks. All were at rank 11 in folds 1, 2, 3, and 5, with reductions from 4.17% to 8.28%.
- At rank 10 the lattice candidate loses, forcing the static prefix. That prefix already deletes groups 1 and 6. The corresponding rank-12 lattice mask omits both groups. Every lattice refinement between those stages lies inside that rank-12 mask. Neither possible ordering of the intermediate pair can contain the required static prefix.
- The scalar probe had one win among three different masks. It was also unreachable. Across all six lattice replays the only safe complete nested mask path was static.

Changing tie-breaking cannot rescue those four grouped wins. A more promising experiment would generate candidates that are compatible with neighboring static prefixes, then score them against the full original objective. Label any restricted construction explicitly.

### Does calibration improvement transfer?

The table uses mean held-out squared logit error, summed over the ten logits per image, and mean top-1 accuracy. The error is lower when the compressed outputs better match the original. The accuracy measures agreement with labels. The uncompressed network scored 98.90%.

| Groups deleted | Static or guarded lattice | Greedy alone | Static guarded with greedy | Greedy masks accepted |
|---:|---:|---:|---:|---:|
| 6/16 | 12.943 · 98.580% | 12.020 · 98.814% | 12.020 · 98.814% | 5/5 |
| 8/16 | 20.935 · 98.380% | 20.994 · 98.370% | 20.994 · 98.370% | 1/5 |
| 11/16 | 64.203 · 96.766% | 54.013 · 96.920% | 59.812 · 96.852% | 2/5 |
| 12/16 | 82.413 · 95.518% | 75.909 · 95.948% | 81.245 · 95.728% | 2/5 |
| 15/16 | 332.575 · 65.424% | 342.246 · 64.712% | 332.575 · 65.424% | 0/5 |

Of the 19 accepted greedy changes, 18 lowered held-out error and raised accuracy. One worsened both at rank 8. The guard also avoided the greedy regression at rank 15. The paired accuracy change at rank 6 averaged +0.234 percentage points with a fold SD of 0.017. At rank 12 it was +0.210 with an SD of 0.288. All ranks and paired SDs are in the [replay log](diagnostics/logs/mnist.log). Folds share a model and test set, and ranks overlap. The 19 changes are correlated and should not be used as independent trials.

Two further checks illustrate why both metrics matter. At rank 11 only, allowing an independent calibration choice between lattice and static reduced held-out error from 64.203 to 63.101 while accuracy fell from 96.766% to 96.746%. Guarding the uncompensated order at this rank yielded 59.878 and 96.576%. These are post-hoc diagnostics. The independent single-budget rule gives up the nested path.

### Replay limits

The archive supplies rounded numbers, orders, and per-fold summaries. These checks do not regenerate weights, activations, candidate orders, or individual predictions. Decimal values were read as fractions so comparisons preserve the recorded digits. Grouped shared numerical residuals below 10⁻²⁴ at rank zero were set to zero for the API. The scalar archive omits both endpoints. The replay supplied zero and a common full-mask placeholder, then repeated the check with twice the placeholder. The decisions agreed. These substitutions provide no evidence about the missing full-mask loss.

## 4. Where time and memory went

Measurements used CPython 3.12.16 on a shared x86-64 Linux worker reporting AMD EPYC 9V74. A fixed positive diagonal plus two rank-one terms supplies the dense moment. Weights have two output rows. Groups are evenly interleaved. Times are medians after a warmup. The benchmark excludes construction of the inputs. The [timing log](diagnostics/logs/measure.log) and [scaling log](diagnostics/logs/scaling.log) give the full ranges. Shared CPU scheduling makes small timing differences unreliable.

### Preparation cost

One call to the [planner](https://github.com/kummahiih/guarded-lattice-pruning/blob/157f03c07fd108d4f7208d06c747198c5fbcf032/src/guarded_lattice_pruning/planner.py#L86-L115) requested one midpoint budget. Five timed runs per case.

| Width | Groups | Static only | Default | Default behavior |
|---:|---:|---:|---:|---|
| 4 | 4 | 2.46 ms | 4.57 ms | Exact proposal |
| 6 | 6 | 8.47 ms | 18.81 ms | Exact proposal |
| 8 | 8 | 19.62 ms | 43.66 ms | Exact proposal |
| 9 | 9 | 26.67 ms | 28.31 ms | Static fallback |
| 16 | 16 | 162.00 ms | 161.49 ms | Static fallback |
| 24 | 24 | 822.90 ms | 827.76 ms | Static fallback |
| 16 | 8 | 96.17 ms | 272.71 ms | Exact proposal |
| 24 | 8 | 312.64 ms | 963.09 ms | Exact proposal |
| 32 | 8 | 684.69 ms | 2,265.45 ms | Exact proposal |

The apparent speedup from eight to nine singleton groups comes from dropping the lattice proposal. The eight-group limit controls subset count, while increasing group width still makes every factorization more expensive. In the network adapter each channel is one group, so width nine already triggers the fallback.

### Profiling a single midpoint budget

| Width / groups | Full refits | Distinct refit masks | Determinant calls | Profile time in refit | Profile time in exact flag |
|---|---:|---:|---:|---:|---:|
| 8 / 8 | 27 | 17 | 255 | 62.2% | 36.8% |
| 24 / 8 | 27 | 19 | 255 | 50.8% | 48.8% |
| 24 / 24 | 50 | 48 | 0 | 99.6% | <0.1% |

The percentages come from separate cProfile runs. At width 24 and eight groups, a separately timed two-pass scan took **41.7 µs** on prepared curves. The static score calculation took 122 ms, one static loss curve 128 ms, the alternative curve 131 ms, and the flag 441 ms. Component medians were measured separately and need not add to the plan median.

- [Sensitivity and curves](https://github.com/kummahiih/guarded-lattice-pruning/blob/157f03c07fd108d4f7208d06c747198c5fbcf032/src/guarded_lattice_pruning/sensitivity.py#L20-L44) call [refit](https://github.com/kummahiih/guarded-lattice-pruning/blob/157f03c07fd108d4f7208d06c747198c5fbcf032/src/guarded_lattice_pruning/reconstruction.py#L46-L62) once per group and once per prefix. Each call validates, factors the full moment, solves for weights, and computes a residual. This happens even when only a loss is consumed.
- With n groups and B distinct requested fits, the current static path makes 2n + 1 + B full refits. With an exact proposal it makes 3n + 2 + B, plus 2ⁿ − 1 nonempty subset determinants. A full refit takes order d³ + md² arithmetic operations for width d and output size m. Rational numerator and denominator growth adds cost. For singleton groups at fixed m, repeated static refitting alone has quartic arithmetic growth in d.
- Caching could remove ten of 27 calls at width eight, but only two of 50 on the 24-singleton path. Reusing the factorization across a whole order has a larger potential benefit. Track both places that reference refit when testing this. Counting only the final fits returned by the planner misses the inner calls.
- The [calibration code](https://github.com/kummahiih/guarded-lattice-pruning/blob/157f03c07fd108d4f7208d06c747198c5fbcf032/src/guarded_lattice_pruning/network.py#L48-L55) materializes all validated inputs and post-ReLU rows. Repeating the same seven rows to 70, 700 and 7,000 inputs produced peak traced allocations of 31,104, 306,144 and 3,056,544 bytes respectively. This measures Python allocations during moment collection, excluding the existing input and model. It does not measure total process or GPU memory.

### Guard-only scaling

Here the inputs were prebuilt rational loss curves and adjacent pair swaps with alternating safe and unsafe choices. Every returned order was checked. The measurements exclude moment creation, proposal generation and scoring.

| Groups | Segment | Two-pass |
|---:|---:|---:|
| 8 | 0.032 ms | 0.034 ms |
| 768 | 1.77 ms | 2.25 ms |
| 4,096 | 10.06 ms | 13.22 ms |
| 11,008 | 30.99 ms | 44.87 ms |

Only the guards were exercised at these larger sizes. The planner still rebuilds prefix sets to recover selected losses. That quadratic bookkeeping is an eventual cleanup once larger candidate orders can be supplied. The scans themselves are a low priority.

## 5. Recommended next changes

| Priority | Deliverable | How to tell it worked |
|---|---|---|
| 1 | Recomputed greedy comparator | Match independent extension losses on the existing cases and the five-channel witness. Compare raw greedy and guarded greedy against static at every budget. Record preparation cost. |
| 2 | Reverse elimination for full loss curves | Preserve the direct oracle. Match every prefix for all orders of the small fixtures and noncontiguous groups. Count at most one full factorization per order with no intermediate coefficient refits. Benchmark against the same cases above. |
| 3 | Shared scoring work and candidate input | Score singleton or grouped deletions from one factorization and the appropriate inverse blocks. Verify every score against direct refit. Accept a supplied order, evaluate shared masks once, and build coefficients only at requested ranks. |
| 4 | Streaming calibration and restricted proposals | Check exact moment equality across partitions. Require bounded working memory at fixed width. Compare conditional local proposals with static and greedy on the full objective. Record true exposed ranks separately from refinements. |
| 5 | Pretrained deployment test | Follow the [admission and model plan](https://github.com/kummahiih/guarded-lattice-pruning/blob/157f03c07fd108d4f7208d06c747198c5fbcf032/doc/tasks/after-mvp.md). After dependency and artifact review, test a physically narrowed, stock-reloadable model with separate calibration and test data. Report quality, serialized bytes, peak memory, latency, throughput and preparation cost at matched shapes. |

Maintain the exact enumeration cap. Raising it from eight to sixteen groups would take the number of nonempty subsets from 255 to 65,535 before considering matrix size. Keep the existing Python paths as oracles for a future numerical backend. The current evidence gives little reason to write a compiled guard.

### Proposed follow-up task

This proposal is outside the [completed MVP queue](../../tasks/README.md).

> A possible GLP-08 task would add a recomputed greedy comparator using only the existing exact refit and standard library. Starting from the empty deletion mask, score every one-group extension of the current mask against the original W and H. Select the least total refitted loss with the original group ID as tie-breaker. Return the order and complete curve. Keep the existing planner defaults unchanged. Test A, both signs of C, a noncontiguous group case, ties, and the five-channel witness below. Verify every choice against all remaining extensions, feed the curve to the existing guards, and run the entire suite. Report results and stop before any performance changes, dependency installation or model acquisition.
>
> For the witness, use singleton groups, W = ((1,1,-1,1,1),) and H = ((6,5,2,0,0),(5,16,12,0,0),(2,12,16,0,0),(0,0,0,24,24),(0,0,0,24,32)). This is the unnormalized Gram matrix. Expect greedy order (0,3,2,1,4) and losses (0,4,10,335/16,26,124). At rank three, static costs 103/4 and the lattice guards cost 20. Greedy wins at rank two.

The [diagnostics](diagnostics/README.md) include the test scripts, logs, input hashes and rerun instructions. Model weights and MNIST data are excluded.
