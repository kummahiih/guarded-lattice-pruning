# GLP-24 · MiniLM retrieval pilot

**Frozen 2 January 2027. Execution on hold.** The [preflight](../../../src/guarded_lattice_pruning/minilm_preflight.py) checks three local snapshots without importing a model library. The [tests](../../../tests/test_minilm_preflight.py) use invented inputs. No pretrained weights or retrieval rows were acquired, and no inference ran.

## Input register

These are registry observations. Independently authenticate each local manifest, its SHA-256 pin and its rights review before use. Preserve the source revision and the conversion record for every derived file. No local pins or cleared rights records are available here.

| Input | Frozen source | Required review |
|---|---|---|
| Encoder and vocabulary | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | [Card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md) declares Apache-2.0. Check the vocabulary, upstream notices and the contemplated local modifications. |
| Candidate articles and claims | [BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact/blob/b3b5335604bf5ee3c4447671af975ea25143d4f5/README.md) at `b3b5335604bf5ee3c4447671af975ea25143d4f5` | CC-BY-SA-4.0 in the Hub record. Review the corpus and query Parquet conversions separately from judgments. |
| Train and test judgments | [BeIR/scifact-qrels](https://huggingface.co/datasets/BeIR/scifact-qrels/commit/2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029) at `2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029` | CC-BY-SA-4.0 in the Hub record. Establish permission to use both splits and review the conversion to headerless TSV. |

[SciFact's upstream terms](https://github.com/allenai/scifact/blob/68b98a56d93e0f9da0d2aab4e6c3294699a0f72e/LICENSE.md) distinguish claims and evidence annotations (CC BY 4.0), abstracts (ODC-By 1.0) and code (Apache-2.0). [ODC-By §2.4](https://opendatacommons.org/licenses/by/1-0/) leaves individual content rights to be checked. Resolve abstract rights, attribution, conversion and share-alike obligations for the intended use before acquisition. Keep raw material and private split records out of Git.

### Model contract

- The [registry](https://huggingface.co/api/models/sentence-transformers/all-MiniLM-L6-v2?blobs=true) at the pinned revision lists [model.safetensors](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/model.safetensors) at 90,868,376 bytes with published SHA-256 `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`. Require 103 FP32 parameter tensors (22,713,216 elements), including the pooler, plus the [legacy position buffer](https://github.com/huggingface/transformers/issues/43784). That last key must be `embeddings.position_ids`, I64 [1, 512], exactly 0 through 511. This is an expected layout inferred from metadata. The real header remains uninspected.
- Require the [sanitized stock configuration](../glp-22/README.md#local-execution-policy). The [source config](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/config.json) has Git blob ID `72b987fd805cfa2b58c4c8c952b274a11bfd5a00`. The conversion must verify its defaults, then retain only `bert`, `BertModel` and the seven dimensions. Use six blocks, hidden size 384, FFN width 1,536, 12 heads, 512 absolute positions, two token types and 30,522 words. Retain GELU, LayerNorm epsilon 1e-12, padding ID 0, encoder mode, eager attention and the pooler. Use evaluation mode with dropout off.
- Stage just that config, the unchanged weights and [vocab.txt](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/vocab.txt) (231,508 bytes, Git blob ID `fb140275c155a9c7c5a3b3e0e77a9e839594a938`). Use the [stock WordPiece tokenizer](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/bert/tokenization_bert.py) with the ordered vocabulary and [pinned settings](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/raw/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/tokenizer_config.json). Enable basic tokenization, lowercase and Chinese character splitting, with default accent stripping. Require PAD, UNK, CLS, SEP and MASK IDs 0, 100, 101, 102 and 103. Use single sequences with CLS and SEP, right truncation to **256 tokens including specials**, right padding, token type zero and no prompts.
- GLP-16 and GLP-22 enforce file identities and roles. Limit both config and tensor header to 64 KiB for this layout. Check keys, dtypes, dimensions and exact contiguous byte coverage before allocation. Only the verified position buffer may be omitted when populating the modern stock model, which recreates it. Require finite values and strict parameter agreement at load and after clean offline reload. Reject extra files, custom code, pickle, shards, remote retrieval and automatic fallback.

### Retrieval and split identity

Use the [split checker](../../../src/guarded_lattice_pruning/_minilm_data.py) on a separately reviewed conversion. Require UTF-8 `corpus.jsonl` and `queries.jsonl` with just a string ID and text under `id` and `text`. Join title and abstract with one space and trim the result. Use claim text alone for queries. Prefix document IDs with `d:` and query IDs with `q:` during conversion, including in the judgments, to keep the two source namespaces distinct. Require `train.tsv` and `test.tsv` with query ID, document ID and literal grade 1. Limit the two snapshots together to 128 MiB, each JSON line to 64 KiB and each judgment to 512 bytes.

Match 5,183 documents and 1,109 claims to the [809 train claims and 919 pairs](https://ir-datasets.com/beir#beir/scifact/train) and [300 test claims and 339 pairs](https://ir-datasets.com/beir#beir/scifact/test). Reject unknown references, duplicate pairs, repeated or overlapping IDs and duplicate texts after NFKC, case folding and whitespace collapse. Stop on discrepancies. Do not silently drop records.

Use one pilot draw. Sort training claim IDs by SHA-256 of UTF-8 `2401:` followed by the ID. Take the first 512 whole claims for calibration, the next 128 for validation and exclude the rest. Use judgments solely to establish membership and score final retrieval. Training and test judgments can reference a common article. **No article text or grade enters calibration or validation.** Seal all 300 test queries and all 5,183 candidates for the final paired comparison.

Freeze the returned split digests before any fitting. They bind each split name and ordered ID to its normalized text digest. The manifests bind the original bytes separately. Compare the four digests on every subsequent run and stop on drift. Actual digests are pending approved local inputs. Store them privately. The small test fixture has different counts and cannot satisfy the real input contract.

## Frozen comparisons

Keep the original width 1,536 as a separate reference. Use zero-based singleton channel IDs. Round retained widths to the nearest multiple of eight, favoring greater retention at a tie. Coalesce identical widths and preserve their request labels. The following are [planned budgets](../../../src/guarded_lattice_pruning/evaluation.py) and parameter counts for all six blocks narrowed together.

| Requested deletion | Retained width | Actual deletion | Model parameters |
|---:|---:|---:|---:|
| 10% | 1,384 | 9.8958% | 22,011,888 |
| 20% | 1,232 | 19.7917% | 21,310,560 |
| 30% | 1,072 | 30.2083% | 20,572,320 |
| 40% | 920 | 40.1042% | 19,870,992 |
| 50% | 768 | 50.0000% | 19,169,664 |
| 60% | 616 | 59.8958% | 18,468,336 |
| 75% | 384 | 75.0000% | 17,397,888 |

First probe block 0 in memory. Then narrow all six FFNs simultaneously using frozen teacher inputs. Stream each layer's post-GELU consumer inputs in chunks of at most 256 valid rows. Count CLS and SEP, exclude padding using the binary attention mask and stop before the next whole claim would exceed 16,384 valid tokens. Record actual claim and token counts and the digest of the consumed prefix. Fix the same rows for every arm. Use all validation claims solely for held-out reconstruction.

Use [FP64 moments and refits](../../../src/guarded_lattice_pruning/numpy_backend.py) with the uncentered mean of outer products plus $10^{-4} I$ throughout selection and refitting. Share static sensitivity scores and break score ties by original ID. Slice the producer rows and biases in original order, refit retained consumer columns jointly and preserve the output bias. Allow different retained IDs across layers at the same width.

| Order | Raw | Segment guard | Two-pass guard |
|---|---|---|---|
| Static sensitivity | `static` | — | — |
| Conditional lattice | `windows` | `windows_segment` | `windows_two_pass` |
| Within-window reversal | `reversal` | `reversal_segment` | `reversal_two_pass` |

Partition the static deletion order into consecutive blocks of **seven** IDs with a shorter final block. Generate one conditional proposal per block given all preceding deletions and one non-lattice proposal by reversing exactly the same block. Both orders rejoin static at block boundaries. Eight-ID blocks would force identical masks at every planned width. With seven, only the 40% cut (616 deletions) forces a tie. Keep its zero in the summary.

Score every prefix on the full layer. Apply the [GLP-21 checks](../glp-21/README.md) with absolute tolerance 1e-11, relative tolerance 1e-9 and the larger conditioning floor when required. Refit close pairs directly, veto unresolved choices and recheck the actual stored FP32 fits against stored static at all export ranks. Restore the entire static path on a failed challenger or ambiguous or reversed stored gain. Evaluate unguarded orders independently and preserve raw losses, including regressions. Reject an unreliable baseline. Record condition, rank, pivot, residual, direct rechecks and fallback reasons. Limit recomputed greedy to fixture sites with at most 64 groups. Exclude global enumeration, further proposals, changed-activation calibration, training and tuning on final outcomes.

## Measurement and decision rules

- Use the [GLP-22 candidate](../glp-22/profile.json) on Linux x86-64, glibc ≥2.28, CPython 3.12.16, NumPy 2.6.0, Torch 2.16.0+cpu, Transformers 5.27.1, Tokenizers 0.23.3 and Safetensors 0.8.0. Freeze the reviewed image, native inventory, CPU, core affinity, power policy and deterministic settings before execution. Use one thread including BLAS, eager FP32 CPU inference, batch one and padded length 256 everywhere. Exclude AMP, GPU, compilation and network access.
- Process one site and one active export at a time on an 8 GiB host. Cap RSS at 6 GiB and FP64 workspace at 1 GiB. The [workspace estimate](../../../src/guarded_lattice_pruning/_fp64_plan.py) is 257,414,616 bytes for three fit sets. Adding three original payloads, bounded activation and retrieval buffers and a 2 GiB runtime reserve gives **2,711,056,856 bytes**. All seven widths fit this estimate. Enforce limits externally and measure actual peaks.
- Require fresh stock offline reload without GLP, strict keys and shapes, the planned parameter count, and output agreement with the in-memory export on validation inputs (absolute and relative tolerances 1e-5). Require at least three distinct smaller widths with reduced parameter counts and total file bytes. Record each failure or exclusion. Never substitute the original for a missing export.
- For retrieval, take the attention-masked mean of the final hidden states over valid tokens, then L2 normalize. Reject empty, nonfinite or zero-norm embeddings. Encode both sides with the same model. Rank by descending dot product accumulated in FP64, breaking ties by ascending document ID. Use [macro nDCG@10 and recall@10](../../../src/guarded_lattice_pruning/evaluation.py) with linear grades and zero gain for unjudged hits.
- Time the same first pretokenized validation example through normalized embeddings. Use 20 warm-ups, 100 synchronized timings and five fresh process runs per condition in randomized paired order (seed 2402). Cap each timing process at 900 seconds and the full pilot at 24 hours. Separate cold load, preparation and inference. Record parameter and file bytes, MACs, peak RSS, available allocator peaks, preparation seconds, p50/p95 latency, throughput and break-even inference count where time is saved. Report regressions and missing measurements.
- Report guarded objectives and raw calibration and validation MSE summed over outputs per valid token for each site and width. Show paired differences and relative changes against static. Count distinct candidate masks, ties, strict wins, reachable wins, accepted wins, gain per acceptance, gain lost to nesting and all-rank gain including zeros. Leave zero-denominator ratios undefined.
- The primary summary is mean paired nDCG@10 change for `windows_two_pass` versus `static` across all seven widths. Bootstrap 300 whole queries with replacement 2,000 times (seed 2403), sharing each sample across all widths and arms. Report the 95% percentile interval conditional on this one draw. Claim improvement only with a complete curve and a positive lower bound. Report the corresponding comparison to `reversal_two_pass` and recall differences as descriptive. Keep paired process traces and uncertainty separate from query variation. A single pilot cannot show generality.

## Verification and handoff

`trial_plan()` needs no files. For an authorized check, supply `preflight(model, data, qrels, rights=..., profile=..., observed=..., as_of=...)` with three `Staging(root, manifest, trusted_sha256)` values. Use external manifests, independently established rights references keyed by source name, a reviewed profile, a separate machine inventory and the assessment date. The result binds the plan, split digests, pins and holds. Fixture mode accepts only synthetic identities and always reports a hold.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_minilm_preflight.py' -v
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_*.py' -v
```

All 15 focused and 341 standard-library tests passed without skips. A repeat with optional backends blocked recorded zero import attempts.

**GLP-25 remains on hold.** Obtain the reviewed CPU environment, rights decisions, independent pins and explicit acquisition and run permissions. Enforce the [offline controls](../glp-22/README.md#local-execution-policy) before imports, recheck immutable inputs and test the runner on the GLP-23 fixture first. Development results on the synthetic BERT confer no pretrained approval.
