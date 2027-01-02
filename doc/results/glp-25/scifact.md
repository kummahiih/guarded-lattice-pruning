# GLP-25 · MiniLM on SciFact

**Narrower models ran faster. Static pruning beat the two-pass lattice proposal on the primary retrieval comparison.** This is a desktop development result from one calibration draw on one CPU. All 50 conditions completed with stock reloads and five timing rounds each.

[All 50 conditions](scifact.csv) · [294 layer fits](scifact-layers.csv) · [Run instructions](README.md#run-the-scifact-comparison) · [Comparison protocol](../glp-24/README.md#frozen-comparisons)

## Where compression helped

The best observed nDCG@10 was **0.654519 at width 920**, ahead of the original by 0.009438. All seven methods tied there by design. Deleting 616 of 1,536 channels removes 88 complete windows of seven, so reordering within a window cannot change the retained set at this cut. Static pruning achieved the same score with the shortest planning time.

For static pruning at 920, total file size fell **12.51%**, median latency fell **20.86%**, and throughput rose **26.28%**. The five paired process medians were 9.89–10.17 ms faster than the original. The size reduction applies to the whole export. Only the six feed-forward blocks were narrowed.

### Original and static exports

| Requested cut | Actual cut | Width | Parameters | File bytes | nDCG@10 | Recall@10 | p50 ms | p95 ms | Examples/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0% | 1,536 | 22,713,216 | 90,864,419 | 0.645082 | 0.783333 | 48.41 | 48.59 | 20.64 |
| 10% | 9.90% | 1,384 | 22,011,888 | 88,059,107 | 0.649442 | 0.786667 | 45.91 | 46.26 | 21.75 |
| 20% | 19.79% | 1,232 | 21,310,560 | 85,253,795 | 0.647338 | 0.775000 | 43.23 | 43.61 | 23.11 |
| 30% | 30.21% | 1,072 | 20,572,320 | 82,300,835 | 0.650294 | 0.793333 | 40.49 | 40.90 | 24.65 |
| 40% | 40.10% | 920 | 19,870,992 | 79,495,506 | 0.654519 | 0.784000 | 38.31 | 38.53 | 26.07 |
| 50% | 50.00% | 768 | 19,169,664 | 76,690,194 | 0.639594 | 0.790000 | 35.78 | 36.06 | 27.91 |
| 60% | 59.90% | 616 | 18,468,336 | 73,884,882 | 0.630973 | 0.771000 | 33.12 | 33.40 | 30.13 |
| 75% | 75.00% | 384 | 17,397,888 | 69,603,090 | 0.622353 | 0.773778 | 28.98 | 29.32 | 34.45 |

Unguarded reversal at 768 was another useful tradeoff. It scored 0.645717 nDCG@10 and 0.796667 recall@10 at 35.73 ms median latency. Raw windows at 768 tied that recall. At the smallest width, static pruning cut latency by 40.14% but lost 0.022729 nDCG@10 against the original. These are exploratory observations across many conditions. The trial did not test superiority over the original at a selected width.

## Did the guard improve retrieval?

The prespecified comparison averages the paired change in nDCG@10 across all seven widths, including the forced tie. Two-pass windows beat static at one width, tied at three and lost at three. The two smallest widths accounted for most of the decline.

| Two-pass windows minus | Mean Δ nDCG@10 | Reported 95% interval | Mean Δ recall@10 |
|---|---:|---:|---:|
| Static (primary) | −0.001113 | [−0.002282, −0.000084] | −0.001905 |
| Two-pass reversal | −0.000828 | [−0.002311, +0.000616] | −0.002381 |

The primary interval favors static. The reversal comparison includes zero. The runner resampled 300 whole queries 2,000 times with paired draws across widths (seed 2403). This interval describes query variation conditional on this calibration draw. It does not cover other models, datasets or machines.

| Width | Static nDCG@10 | Two-pass windows nDCG@10 | Δ nDCG@10 | Δ optimized loss | Δ validation loss |
|---:|---:|---:|---:|---:|---:|
| 1,384 | 0.649442 | 0.648438 | −0.001004 | −0.000292 | −0.000674 |
| 1,232 | 0.647338 | 0.647637 | +0.000298 | −0.000804 | +0.000314 |
| 1,072 | 0.650294 | 0.650294 | 0 | 0 | 0 |
| 920 | 0.654519 | 0.654519 | 0 | 0 | 0 |
| 768 | 0.639594 | 0.639594 | 0 | 0 | 0 |
| 616 | 0.630973 | 0.627514 | −0.003458 | −0.000958 | −0.003140 |
| 384 | 0.622353 | 0.618728 | −0.003625 | −0.020884 | −0.026206 |

Lower loss is better. The guard improved the damped calibration objective at four cuts and tied at three. At 384, even the held-out reconstruction loss improved while retrieval got worse. The guard protects a local reconstruction objective. Its guarantee does not extend to retrieval quality.

### Decisions over all deletion ranks

These counts cover all six blocks once per method. Each path supplies seven widths. A win is a strictly better candidate at a distinct mask under the numerical checks.

| Proposal and guard | Distinct | Ties | Wins | Reachable | Accepted | Gain per acceptance | Missed gain | Rechecks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Windows, segment | 6,967 | 0 | 4,034 | 2,395 | 1,866 | 0.030589 | 59.2909 | 25 |
| Windows, two-pass | 6,967 | 0 | 4,034 | 2,395 | 2,395 | 0.036895 | 28.0072 | 25 |
| Reversal, segment | 7,896 | 0 | 3,682 | 2,254 | 2,254 | 2.859884 | 75.6557 | 14 |
| Reversal, two-pass | 7,896 | 0 | 3,682 | 2,254 | 2,254 | 2.859884 | 75.6557 | 14 |

Two-pass windows accepted 529 more wins than the segment guard. Both guards produced identical retrieval scores and layer losses at every exported width within each family. No export veto or whole-path fallback occurred. Each window method recorded 30 local fallbacks for unresolved conditional slopes across the six layers (7, 4, 4, 4, 7, 4). Recomputed greedy was limited to fixtures with at most 64 channels.

## Costs and measurement limits

- Each of the 49 smaller models improved median latency in all five paired rounds. Timings cover one pretokenized validation example, padded to 256 tokens, batch one, one CPU thread. Each process used 20 warm-ups and 100 timed inferences. The runner pooled 500 samples per condition for p50 and p95. Throughput uses the mean duration.
- Cold loads took 42.95–43.95 ms by condition median. Twenty-three compact conditions loaded more slowly than the original. Peak reload RSS stayed at 1,449.23–1,449.43 MiB. Of 49 smaller exports, 17 tied the original and 32 used up to 204 KiB more. Preparation peaked at 1,444.45 MiB. These process high-water marks do not establish a memory saving.
- Shared preparation took 394.25 s, including 233.51 s for moments. Planning all seven widths took 12.40 s for static and 31.69 s for two-pass windows. Each export is charged the full shared moments and its method's planning time plus assembly and serialization. Never sum those charges over widths. At 920, the static export's 246.25 s charge breaks even after about 24,385 inferences at the measured median saving.
- The [condition table](scifact.csv) includes the five paired median differences in seconds against the original. MACs are analytical estimates. Export bytes include configuration and weights. In both CSVs, metric deltas subtract static at the same width and relative changes divide that difference by the static value. Empty fields denote inapplicable comparisons or missing selection statistics for unguarded paths. [Layer losses](scifact-layers.csv) sum squared errors over outputs per valid token. Optimized loss includes the declared 0.0001 shift.

## Reproduction and scope

The contributor ran [`ea781b9`](https://github.com/kummahiih/guarded-lattice-pruning/commit/ea781b9ddfd1103461e11659bf029a420f5c617e) on 2 January 2027, using Python 3.14.4, Torch 2.16.0+cpu, Transformers 5.27.1, NumPy 2.6.0, Tokenizers 0.23.3 and Safetensors 0.8.0. The reported model, dataset and judgment revisions match the [input register](../glp-24/README.md#input-register).

To repeat the CPU protocol in `kummahiih/guarded-lattice-pruning`, use the current [desktop setup](README.md#run-the-scifact-comparison) with permission for the inputs. Keep that environment active in the separate checkout below. The original run used separate preparation and inference environments. Record the PyTorch build for any new timing comparison.

```sh
(
  set -e
  cd "$(git rev-parse --show-toplevel)"
  git fetch origin glp-25-minilm-trial
  run_dir="$(mktemp -d)/glp-25"
  git worktree add --detach "$run_dir" ea781b9ddfd1103461e11659bf029a420f5c617e
  cd "$run_dir"
  git rev-parse HEAD
  python3 -IB tools/prepare_minilm.py --scifact
  python3 -IB tools/run_minilm_trial.py --desktop --scifact
)
```

The [desktop split checks](README.md#scifact-preparation-on-desktop) excluded four training claims. Calibration used 512 claims and 11,460 valid tokens. Validation used 128 claims. Retrieval used all 300 test queries against 5,183 articles. No test claim had duplicate normalized text.

The aggregate report is marked complete and development-only. Its SHA-256 is `04d6af23a8bd15a8a4990955e49a5f12fd7897f7cc281e7aa7c4cf95dd57bf58`. The [report tests](../../../tests/test_scifact_results.py) check the published aggregates. Individual query scores and raw timing samples were unavailable for independent interval or quantile reconstruction. The report also lacks the calibration prefix digest, CPU model and evidence of external resource enforcement. The Python version and duplicate handling differ from GLP-24. Formal acceptance remains open pending the [reviewed protocol](../glp-24/README.md#verification-and-handoff).
