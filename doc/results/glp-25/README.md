# GLP-25 · Desktop MiniLM experiments

## Completed SciFact desktop comparison

[**Read the results for all 50 conditions**](scifact.md) · [Measurements](scifact.csv) · [Layer diagnostics](scifact-layers.csv)

Static pruning at width 920 reduced the export by 12.51% and median CPU latency by 20.86%. All seven methods shared the top nDCG@10 at that width. Across the seven widths, two-pass windows averaged 0.001113 below static on nDCG@10. The paired 95% interval favored static. This development trial used a single calibration draw.

## Start with the real encoder

Run from the repository root in the existing Linux BERT environment. These commands are opt-in desktop development checks. They do not clear the [framework review](../glp-22/README.md) or authorize an experiment. Use the [pinned inputs](../glp-24/README.md#input-register) only when permitted.

```sh
source "$HOME/.venvs/glp23/bin/activate"
git log -1 --oneline
python3 -IB tools/prepare_minilm.py
python3 -IB tools/run_minilm_trial.py --desktop
```

[Preparation](../../../tools/prepare_minilm.py) requests only the pinned MiniLM config, vocabulary and single Safetensors file, about 91 MB. It uses public HTTPS without login. It compares source files with the registry identities, sanitizes the config and verifies the tensor layout, offsets and position buffer. Repeating the command checks the local copy. It refuses to overwrite a changed snapshot.

The [offline run](../../../tools/run_minilm_trial.py) uses a clean Linux child process and requires `libseccomp.so.2` to restrict network access. The smoke test uses eight built-in calibration sentences and two validation sentences. It narrows all six FFNs from 1,536 to 768 by static sensitivity and FP64 refitting. Expect two strict stock reloads, 22,713,216 and 19,169,664 parameters, agreement with each in-memory export and a final `PASS smoke`. This checks mechanics only.

### Pretrained desktop smoke result

The contributor reported `PASS smoke` at [`c54b157`](https://github.com/kummahiih/guarded-lattice-pruning/commit/c54b1570545b51a326723cc5abdd4f8ab27ea2fc). Both stock reloads passed the checks against their respective in-memory exports. These figures come from the console output. File bytes cover the re-exported configuration and weights together.

| Measurement | Original | Static | Saved |
|---|---:|---:|---:|
| FFN width per block | 1,536 | 768 | 768 (50%) |
| Parameters | 22,713,216 | 19,169,664 | 3,543,552 (15.60%) |
| Total file bytes | 90,864,419 | 76,690,194 | 14,174,225 (15.60%) |

This run establishes size savings. It did not measure retrieval quality or inference speed.

## Run the SciFact comparison

Only run this section if you have permission to use the corpus, claims and judgments described in the [input register](../glp-24/README.md#input-register). Keep the Parquet reader in a separate preparation environment. These commands leave the GLP-23 environment active for inference.

```sh
python3 -m venv "$HOME/.venvs/glp25-data"
prep="$HOME/.venvs/glp25-data/bin/python"
"$prep" -m pip install --only-binary=:all: pyarrow==27.0.0 numpy==2.6.0
"$prep" -IB tools/prepare_minilm.py --scifact &&
  "$HOME/.venvs/glp23/bin/python" -IB tools/run_minilm_trial.py --desktop --scifact
```

Preparation verifies the published SHA-256 values for the [corpus](https://huggingface.co/datasets/BeIR/scifact/blob/main/corpus/corpus-00000-of-00001.parquet) and [claims](https://huggingface.co/datasets/BeIR/scifact/blob/main/queries/queries-00000-of-00001.parquet) before conversion. It records local hashes for the [two judgment files](https://huggingface.co/datasets/BeIR/scifact-qrels/tree/2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029). The receipts and split hashes detect local drift. They do not provide independent provenance. The runner rechecks all staged files before loading weights.

Allow time for 50 conditions and five randomized timing rounds on one CPU thread. The first round scores 300 test queries against 5,183 articles once per condition. Later rounds time only the first validation example. The runner checks reload parity on all validation embeddings in the first round and on the timed example thereafter. It discards temporary exports, keeps all input records private and prints the path of a timestamped aggregate JSON report under `~/.local/share/guarded-lattice-pruning/glp25`. Only share that report and the revision. An interrupted or failed report has `complete` set to false. The timeout is 900 seconds per stock process and 24 hours overall.

The [experiment](../../../src/guarded_lattice_pruning/_minilm_experiment.py) shares the teacher moments and fits all seven widths of an arm together. Each preparation time charges the whole shared calibration and arm planning pass plus that export's assembly and serialization. Preparation RSS is the running process high-water mark. Inference RSS covers the fresh process including scoring when applicable. Counts of wins and fallbacks describe the all-rank path for each layer, shared across widths. Avoid summing them across repeated widths.

### Monitor the first round

Before the first score, the worker computes 128 reference embeddings. A fresh CPU process loads the export, runs 20 warm-ups and 100 timed predictions, then encodes 5,611 sequences individually (128 validation claims, 300 test queries and 5,183 articles). During this last step the child prints completed counts and elapsed time after roughly every 15 seconds of progress and at completion. These messages go to stderr outside the measured timings. The 900-second limit covers the entire child process. The report gains a result only after scoring.

Revision `ea781b9` runs this step silently. To check a live run from any directory, open a second terminal and run

```sh
watch -n 3 'ps -eww -o pid,ppid,stat,etime,time,pcpu,args | grep -E "[r]un_minilm_trial[.]py|[_]minilm_reload[.]py"'
```

Look for increasing `TIME` on the reload child. The parent normally sleeps while waiting. Ctrl+C in the second terminal closes only the monitor. Leave the checkout unchanged during a trial because each condition launches the script from disk.

### SciFact preparation on desktop

The first desktop attempt at `c54b157` stopped during article validation. The retry at [`8f706d3`](https://github.com/kummahiih/guarded-lattice-pruning/commit/8f706d3bdcc7b25269e63b233854e30791a2c37c) identified three C1 controls (`U+0082`, `U+0094`, `U+0096`) and a left-to-right mark (`U+200E`) in the pinned corpus. Both attempts stopped before claim validation and scoring.

At [`4002885`](https://github.com/kummahiih/guarded-lattice-pruning/commit/4002885c3d292046a5e410ded6f94bc55ba41d17) the corpus passed. Preparation then found repeated normalized claim text before it read the judgments. The error alone did not establish whether the claims were in the same split.

At [`ea781b9`](https://github.com/kummahiih/guarded-lattice-pruning/commit/ea781b9ddfd1103461e11659bf029a420f5c617e) the contributor's desktop passed preparation and offline revalidation. Both checks counted six rows with formatting marks or controls and retained 5,183 distinct article texts. Two training claims matched test texts and two more repeated training texts. All 300 test IDs had distinct normalized text. The [completed development report](scifact.md) includes all six teacher blocks, all 50 conditions and five paired timing rounds.

The desktop comparison differs from the [formal text checks](../glp-24/README.md#retrieval-and-split-identity) in three ways.

- Ignore the four reported characters, soft hyphens, zero-width spaces, joiners and non-joiners, word joiners and byte order marks only when comparing normalized text. The tokenizer still receives the original converted strings. Other nonprintable characters remaining after whitespace normalization trigger an error that lists up to 16 distinct Unicode codes.
- Count repeated article texts while retaining every candidate ID and every judgment. Articles are reserved for retrieval. Claim–article matches and duplicate IDs still stop preparation.
- Reserve the normalized texts of all 300 test IDs. Visit the 809 training IDs in the original seeded order. Skip any text matching a test claim and keep only the first training ID for each remaining text. Take 512 eligible claims as calibration candidates and the next 128 for validation. Stop if fewer than 640 qualify. The calibration token limit still applies.

The console, local receipt and aggregate report give counts for affected rows, repeated articles, excluded training IDs by reason and repeated test texts. Scoring and resampling use each test ID with its own judgments. Identical texts can therefore contribute more than once and may be statistically dependent. Formal GLP-24 preflight still rejects duplicate texts.

## Earlier synthetic rehearsal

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

## Verification and remaining limits

The worker passed all 380 standard-library and 74 numerical tests without skips. Three [report checks](../../../tests/test_scifact_results.py) cover the exported sizes and timing summaries, the individual layer fits and the matched comparisons. A simulated child processed 5,611 invented rows with progress on stderr and a parseable JSON response on stdout. Tests also checked progress intervals, quiet timing-only rounds and timeout reporting. A separate import check recorded zero optional imports from the standard-library suite. [Synthetic conversion tests](../../../tests/test_scifact.py) reproduced both the four-character error and the repeated-claim error on the affected revisions. With the fixes, the tests preserved all 5,183 article IDs, all 300 test IDs, the original tokenizer inputs and all 339 test judgments. The selected calibration and validation IDs matched the receipt after duplicate filtering. With only 639 eligible training claims, preparation stopped before tokenization. One synthetic 384 × 1,536 layer matched direct held-out residuals at all seven retained widths. A test with simulated reloads checked 50 scored cases and 250 timing processes. The default framework tests stopped at GLP-22 with zero tests run. The new synthetic model checks can be run on the desktop with the following command.

```sh
GLP25_LOCAL_DEV=1 PYTHONPATH=src python3 -B -m unittest discover \
  -s tests_optional/models -p 'test_minilm*.py' -v
```

The worker did not acquire the real weights or SciFact data, convert the real Parquet files or run pretrained inference. The desktop path exercises the comparison without formal acceptance. The [frozen protocol](../glp-24/README.md) still requires independently reviewed inputs, a reviewed execution environment, specific authorization, externally enforced resource limits and a measured report. GLP-25 remains open.
