# GLP task queue

**Goal** — keep the small exact implementation as a correctness reference, reduce repeated work and test physically smaller executable models. The [reference MVP results](../results/reference-mvp/README.md) motivate the next comparisons. See the [milestones and prerequisites](after-mvp.md) for what each stage establishes.

In a thread opened on this repository, say **“Implement the next task.”** In an unbound thread, say **“Implement the next task in kummahiih/guarded-lattice-pruning. Read AGENTS.md first.”**

To focus on the [GPU optimizer](#gpu-optimizer) after GLP-12, say **“Implement the next GPU task.”** This selects only the first unchecked GPU entry. The ordinary prompt still follows file order, with GLP-01 through GLP-25 first.

To focus on [Ajax-9B](#ajax-9b), say **“Implement the next Ajax task.”** In an unbound thread, say **“Implement the next Ajax task in kummahiih/guarded-lattice-pruning. Read AGENTS.md first.”** Repeat this prompt after each merge. It selects only the first unchecked AJAX entry.

## Ordered tasks

Each link is a self-contained assignment when read with the shared contract below. Take the first unchecked item in the requested scope. Use the prerequisites for that sequence. Keep progress here so a new thread can recover it from Git. Use one thread at a time. Start the next one after the previous change reaches `main`, or name the same working branch in both threads.

### Reference MVP

- [x] **GLP-01** [Select safe segments](01-segment-guard.md) — take two orders and loss curves, return a nested order.
  - `test_segment_guard.py` passed all 14 tests. Full `unittest` discovery passed all 14 tests with no skips.
- [x] **GLP-02** [Find every feasible two-order improvement](02-two-pass-guard.md) — recover the paper’s strict gain from 23 to 38/9.
  - `test_two_pass_guard.py` passed all 9 tests, including 464 exhaustive cases. Full `unittest` discovery passed all 23 tests with no skips.
- [x] **GLP-03** [Refit one mask exactly](03-refit.md) — compute new weights and loss for one retained column set.
  - `test_refit.py` passed all 13 tests. Full `unittest` discovery passed all 36 tests with no skips.
- [x] **GLP-04** [Build a grouped sensitivity baseline](04-sensitivity.md) — produce a usable baseline order and every refitted prefix loss.
  - `test_sensitivity.py` passed all 12 tests. Full `unittest` discovery passed all 48 tests with no skips.
- [x] **GLP-05** [Construct the exact small flag](05-filtration.md) — return exposed masks and a deterministic refinement.
  - `test_filtration.py` passed all 13 tests. Full `unittest` discovery passed all 61 tests with no skips.
- [x] **GLP-06** [Compose the guarded planner](06-planner.md) — compare complete curves and return requested fits.
  - `test_plan.py` passed all 12 tests. Full `unittest` discovery passed all 73 tests with no skips.
- [x] **GLP-07** [Physically narrow a feed-forward network](07-compact-network.md) — calibrate on seven fixed rows, remove channels and run the smaller model.
  - `test_compact_network.py` passed all 10 tests. Full `unittest` discovery passed all 83 tests with no skips.

### Exact pruning and measured performance

- [x] **GLP-08** [Recompute greedy sensitivity](08-greedy.md) — Choose the best single extension at each step.
  - `test_greedy.py` passed all 9 tests, including all 15 direct refits in E. Greedy beat the lattice at rank two (10 vs 79/4) and lost at rank three (335/16 vs 20). Full `unittest` discovery passed all 92 tests with no skips.
- [x] **GLP-09** [Score an order with reverse elimination](09-reverse-sweep.md) — Compute the full loss curve in one sweep.
  - `test_reverse_sweep.py` passed all 11 tests. Every rank matched direct refits for all 6 A orders, all 24 orders of each sign of C, both grouped C orders, E and multiple outputs. Instrumentation on A confirmed one descending pass and zero refits. Full `unittest` discovery passed all 103 tests with no skips.
- [x] **GLP-10** [Reuse one moment factor for group scores](10-shared-scores.md) — Score all groups without reconstructing each deletion.
  - `test_shared_scores.py` passed all 11 tests. Scores and orders matched direct deletion, including both signs of C and nine groups in F. Two pairs with two outputs used one moment factorization, four column solves, two block factorizations, four block solves and zero refits. Full `unittest` discovery passed all 114 tests with no skips.
- [x] **GLP-11** [Use shared scores and sweeps in the planner](11-planner-reuse.md) — Reserve coefficient reconstruction for requested budgets.
  - `test_planner_reuse.py` passed all 5 tests. Plans matched direct refits on A–F with both guards and in static-only mode. Each distinct order used one sweep. The eight-group midpoint dropped from 27 full refits to one, with zero for no requests and 255 separate flag factorizations in both cases. Full `unittest` discovery passed all 119 tests with no skips.
- [x] **GLP-12** [Guard an externally supplied order](12-supplied-order.md) — Compare greedy or any valid order against the static baseline.
  - `test_supplied_order.py` passed all 9 tests. In F the supplied order bypassed enumeration and gave 38/9 at rank two with two-pass versus 23 with the segment guard. Default mode still fell back to static. Both guards matched the independent greedy comparisons in E and compact outputs matched padded refits at both nonzero budgets in D. Full `unittest` discovery passed all 128 tests with no skips.
- [x] **GLP-13** [Stream exact calibration rows](13-streaming-moment.md) — Bound moment collection memory independently of row count.
  - `test_streaming_moment.py` passed all 6 tests. D and E matched exact moments, plans and compact outputs for lists, generators, uneven partitions and repeated rows. A one-shot iterator with a reused activation buffer verified row-by-row processing. Full `unittest` discovery passed all 134 tests with no skips.
- [x] **GLP-14** [Generate a conditional window order](14-conditional-windows.md) — Construct restricted lattice candidates above eight groups.
  - `test_conditional_windows.py` passed all 11 tests, including 368 exact determinant ratio checks, both G examples and zero-scale fallbacks. On F, three-group windows gave rank-two losses of 38/9 with two-pass and 23 with the segment guard. Full `unittest` discovery passed all 145 tests with no skips.
- [x] **GLP-15** [Measure the optimized reference paths](15-comparison-report.md) — Record matched quality, preparation costs and fallback behavior.
  - `test_reference_metrics.py` passed all 13 tests. Full `unittest` discovery passed all 174 tests with no skips. The [matched comparison and CPU profile](../results/optimized-reference/README.md) verified direct parity on 12 fixed cases. Shared static used one midpoint refit versus 18, 18 and 50 direct refits. The global default fell back to static on F and at 24 groups.

### Local preflight and evaluation

- [x] **GLP-16** [Verify local artifact manifests](16-artifact-manifest.md) — Reject unexpected files and unapproved bytes without loading models.
  - `test_artifact_manifest.py` passed all 19 tests on temporary files, including separate model and dataset approvals, exact inventory, link rejection and streamed byte limits. The focused tests also passed with socket and subprocess calls blocked. Full `unittest` discovery passed all 210 tests with no skips.
- [x] **GLP-17** [Plan matched budgets and retrieval metrics](17-evaluation-contract.md) — Test the evaluation math before loading any model.
  - `test_evaluation_contract.py` passed all 18 tests, covering all seven widths at 1,536 channels, exact ties, grouping, coalesced requests and planner isolation. A single relevant hit at rank two gave recall@10 of 1 and nDCG@10 of 1/log₂(3). Full `unittest` discovery passed all 228 tests with no skips.

### Numerical and framework profiles

- [x] **GLP-18** [Review the CPU numerical environment](18-numerical-profile.md) — Check scanner provenance and the numerical dependency inventory.
  - `test_profile_review.py` passed all 16 tests. Full `unittest` discovery passed all 244 tests with no skips. The [CPU review](../results/glp-18/README.md) holds GLP-19 pending authenticated builds, reconciliation of installed files and verified scanner and advisory coverage. No installs, scanner runs or NumPy imports.
- [x] **GLP-19** [Calibrate and refit one layer in FP64](19-fp64-refit.md) — Compare streamed numerical moments and one-mask solves with exact results.
  - [Desktop results](../results/glp-19/README.md) — Full numerical discovery passed all 15 tests in `test_fp64_refit.py` with no skips, including 180 comparisons against exact refits. All 253 standard-library tests passed with no skips at `98d9f0a`. The desktop run counts for GLP-19 development only. The [GLP-18 review](../results/glp-18/README.md) remains open.
- [x] **GLP-20** [Share numerical factors across scores and budgets](20-fp64-curves.md) — Compute FP64 static scores and complete curves with reusable factors.
  - [Worker results](../results/glp-20/README.md) at `c39e612` — All 14 tests in `test_fp64_curves.py`, all 29 numerical tests and all 259 standard-library tests passed with no skips. The requested worker run used NumPy 2.3.5 for GLP-20 development only. The [GLP-18 review](../results/glp-18/README.md) remains open.
- [x] **GLP-21** [Guard a numerical window challenger](21-numerical-guard.md) — Evaluate restricted orders on the original metric and audit stored fits.
  - [Worker results](../results/glp-21/README.md) — All 17 tests in `test_numerical_guard.py`, all 46 numerical tests and all 276 standard-library tests passed with no skips. All 160 window orders matched the exact reference. An FP32 reversal restored the full static path. The NumPy 2.3.5 run covers development only. The [GLP-18 review](../results/glp-18/README.md) remains open.
- [x] **GLP-22** [Review the optional CPU model environment](22-framework-profile.md) — Extend the reviewed inventory to the offline transformer stack.
  - [CPU framework review](../results/glp-22/README.md) — All 18 tests in `test_framework_profile.py` and all 303 standard-library tests passed with no skips. The worker lacks the model stack. Framework execution remains on hold pending authenticated builds, a full native inventory and verified scanner and advisory coverage.

### Physical exports and pretrained evaluation

- [x] **GLP-23** [Physically narrow a locally constructed BERT](23-bert-adapter.md) — Prove reduced shapes and standard offline save and reload.
  - [Desktop BERT results](../results/glp-23/README.md) — All 5 tests in `test_bert_adapter.py` passed with no skips, including stock offline reload. Narrowing both blocks from 12 to 6 channels saved 204 parameters and 817 export bytes. All 317 standard-library and 52 numerical tests passed on the worker at `3fb9f26`. Accepted for GLP-23 development only. Formal acceptance still requires the [GLP-22 review](../results/glp-22/README.md).
- [x] **GLP-24** [Prepare the MiniLM trial and validate local inputs](24-minilm-preflight.md) — Freeze the experiment and verify artifact, data and resource constraints.
  - [MiniLM protocol](../results/glp-24/README.md) — All 15 tests in `test_minilm_preflight.py` and all 341 standard-library tests passed with no skips or optional backend imports. Seven reduced widths fit the estimated memory budget. Synthetic inputs only. GLP-25 awaits a reviewed environment, rights clearance, independently pinned local inputs and run permission.
- [ ] **GLP-25** [Measure the first pretrained compression trial](25-minilm-trial.md) — Evaluate quality and resource use on physically narrower stock exports.

## GPU optimizer

Read the [PyTorch plan, memory limits and tests](gpu/README.md) alongside each assignment. This sequence needs GLP-12 and each preceding GPU entry. It can start before GLP-13 through GLP-25. Reuse shared numerical work as it lands. GPU-07 delivers a usable planner for supplied orders. GPU-11 and GPU-12 require measured CUDA execution. The task prompt does not authorize installing packages or fetching models.

- [x] **GPU-01** [Estimate optimizer memory before allocation](gpu/01-memory.md) — Plan tiles and refuse oversized workloads without importing PyTorch.
  - `test_gpu_memory.py` passed all 16 tests, including the FP64 and FP32 desktop sizes, one-byte shortfalls, tile reduction, resident inputs and streamed fits. Full `unittest` discovery passed all 161 tests with no skips. Standard-library estimates only. No PyTorch or CUDA execution.
- [x] **GPU-02** [Review the optional PyTorch and CUDA environment](gpu/02-profile.md) — Check artifacts and driver compatibility separately from CPU approval.
  - `test_gpu_profile.py` passed all 17 tests. Full `unittest` discovery passed all 191 tests with no skips. The [environment review](../results/gpu-02/README.md) holds both targets. CPU lacks a verified PyTorch installation and CUDA also lacks a reviewed device, driver and runtime. Standard-library checks only. No scanner, PyTorch or CUDA execution.
  - [Desktop follow-up](../results/gpu-02/desktop.md) — All 20 tests in `test_gpu_profile.py` and all 288 standard-library tests passed with no skips. All 29 planned package versions matched the reported inventory, with pip and NumPy also present. The NVIDIA packages match the loaded module and the reported driver meets the CUDA 13.2 Update 2 version requirement. Both desktop targets remain on hold pending authenticated artifacts, native library reconciliation and advisory review. The separate worker holds are unchanged.
  - [Offline desktop verification](../results/gpu-02/desktop.md#check-the-desktop-files-offline) — Both contributor runs at `002081f` checked 20,375 files across 31 distributions with zero discrepancies. The startup hook and shim matched the setuptools sources. The installed nvJitLink version satisfies the reported requirement. Only documentation changed between the reported PyTorch source revision and the release tag. All 8 tests in `test_desktop_files.py` and all 296 standard-library tests passed with no skips. Both execution holds remain in place.
- [x] **GPU-03** [Stream calibration into a tensor moment](gpu/03-moments.md) — Accumulate valid activation rows with batched matrix products.
  - [Desktop results](../results/gpu-03/README.md) at `7440dce` — `test_torch_moments.py` and full torch discovery each passed the same 13 tests on CPU and CUDA (RTX 4070 Ti) with no skips. All 193 standard-library tests passed, including 18 in `test_gpu_memory.py`. This development merge counts the desktop run for GPU-03 only. The [GPU-02 review](../results/gpu-02/README.md) remains open.
- [x] **GPU-04** [Refit one mask on the selected device](gpu/04-refit.md) — Solve the retained system and audit the reconstructed weights.
  - [Desktop results](../results/gpu-04/README.md) at `71bf3a5` — `test_torch_refit.py` passed 14 tests and full torch discovery passed 27 tests on each of CPU and CUDA with no skips. All 248 standard-library tests passed with no skips, including 20 in `test_gpu_memory.py` and 13 in `test_refit.py`. The [GPU-02 review](../results/gpu-02/README.md) remains open. The desktop results are accepted for GPU-04 development only.
- [x] **GPU-05** [Batch static group sensitivity solves](gpu/05-scores.md) — Reuse one full factor and tile joint precision blocks.
  - The contributor reported success for the desktop CPU and CUDA checks requested for `0f45b15`. The source defines 12 tests in `test_torch_scores.py` and 39 in the full PyTorch suite. No transcript was supplied to verify the revision, run counts or skips. All 253 standard-library tests passed here with no skips, including 22 in `test_gpu_memory.py`, 3 in `test_score_order.py` and 11 in `test_shared_scores.py`. Accepted for GPU-05 development only. The [GPU-02 review](../results/gpu-02/README.md) remains open.
- [x] **GPU-06** [Obtain all prefix losses in one tensor pass](gpu/06-curves.md) — Use a triangular factor and reverse cumulative energy.
  - The contributor reported success for the desktop CPU and CUDA checks requested for `47ab846`. The source defines 13 tests in `test_torch_curves.py` and 52 in the full PyTorch suite. No transcript was supplied to verify the revision, run counts or skips. All 255 standard-library tests passed here with no skips, including 24 in `test_gpu_memory.py` and 11 in `test_reverse_sweep.py`. Accepted for GPU-06 development only. The [GPU-02 review](../results/gpu-02/README.md) remains open.
- [x] **GPU-07** [Connect the tensor optimizer to guarded selection](gpu/07-plan.md) — Expose a usable planner with requested fits and explicit fallback.
  - The contributor reported success for the desktop CPU and CUDA checks requested for `e717669`. The source defines 15 tests in `test_torch_plan.py` and 67 in the full PyTorch suite. No transcript was supplied to verify the revision, run counts or skips. All 272 standard-library tests passed here with no skips, including 6 in `test_guard_flags.py`, 8 in `test_numerical_selection.py` and 3 in `test_stage_timer.py`. Accepted for GPU-07 development only. The [GPU-02 review](../results/gpu-02/README.md) remains open.
- [x] **GPU-08** [Batch conditional lattice windows](gpu/08-windows.md) — Compute bounded local proposals without per-subset device transfers.
  - The contributor reported success for the desktop CPU and CUDA checks requested for `597eb06`. The source defines 14 tests in `test_torch_windows.py` and 81 in the full PyTorch suite. No transcript was supplied to verify the revision, run counts or skips. All 285 standard-library tests passed here with no skips, including 7 in `test_window_hull.py`, 26 in `test_gpu_memory.py` and 11 in `test_conditional_windows.py`. Accepted for GPU-08 development only. The [GPU-02 review](../results/gpu-02/README.md) remains open.
- [x] **GPU-09** [Vectorize recomputed greedy pruning](gpu/09-greedy.md) — Batch the remaining scores at each sequential decision.
  - The maintainer accepted the [desktop results](../results/gpu-09/README.md) at `5c5c802` as formal GPU-09 validation. `test_torch_greedy.py` passed 17 tests and full PyTorch discovery passed 98 on each of CPU and CUDA (RTX 4070 Ti) with no reported skips. Both used PyTorch `2.16.0+cu132`. All 323 standard-library tests passed with no skips, including 7 in `test_greedy_path.py`, 9 in `test_greedy.py` and 28 in `test_gpu_memory.py`. The [GPU-02 environment review](../results/gpu-02/desktop.md) remains separate.
- [x] **GPU-10** [Audit an optional FP32 execution policy](gpu/10-precision.md) — Recheck uncertain rankings and exported coefficients against FP64.
  - [Desktop results](../results/gpu-10/README.md) at `90f1aae` — `test_torch_precision.py` passed 17 tests and full PyTorch discovery passed 115 on each of CPU and CUDA (RTX 4070 Ti) with no reported skips. Both used PyTorch `2.16.0+cu132`. All 332 standard-library tests passed without skips, including 3 in `test_precision_scope.py`, 11 in `test_numerical_selection.py` and 28 in `test_gpu_memory.py`.
- [x] **GPU-11** [Verify the optimizer on a real CUDA device](gpu/11-cuda-parity.md) — Verify actual device use and quantify drift on matched inputs.
  - [Desktop results](../results/gpu-11/README.md) at `d4c252e` — `test_cuda_optimizer.py` and full CUDA discovery each passed the same 6 tests. Both traces recorded 2,164 kernels on the RTX 4070 Ti. All decisions matched across CPU and CUDA in FP64 and audited FP32. Full PyTorch discovery passed 115 tests on each device. All 347 standard-library tests passed. No skips were reported.
- [x] **GPU-12** [Measure CPU versus CUDA on desktop-sized layers](gpu/12-benchmark.md) — Report crossover, memory peaks and whether GPU acceleration helps.
  - [Desktop benchmark](../results/gpu-12/README.md) at `01ce9fb` — The RTX 4070 Ti won 17 of 18 warmed comparisons at matched quality. CPU won all first calls at widths 768 and 1,536. The time budget excluded 11,008 and 12,288. All 6 tests in `test_cuda_benchmark.py`, 12 full CUDA tests, 115 PyTorch tests on each device and 375 standard-library tests passed without reported skips.

## Ajax-9B

Read the [Ajax plan and test instructions](ajax/README.md) with the selected prompt. Start after GLP-16, GLP-17 and GPU-07, then proceed in AJAX order. There is no dependency on the MiniLM trial or the remaining GPU tasks. AJAX-01 through AJAX-05 use generated inputs. From AJAX-06 onward, completion requires results from authorized real runs. The task prompt alone does not authorize downloads or external runs.

- [x] **AJAX-01** [Check the Ajax model and adapter inventory](ajax/01-inventory.md) — Validate a synthetic snapshot and identify the exact metadata needed for a real run.
  - [Generated inventory](../results/ajax-01/README.md) — All 24 tests in `test_ajax_inventory.py` and all 356 standard-library tests passed with no skips. Two text blocks and rank-two MLP and attention adapters were checked without opening weights, importing tensor frameworks or using the network. Real identities and payload hashes remain unverified.
- [x] **AJAX-02** [Narrow a synthetic Qwen-style gated MLP](ajax/02-gated-mlp.md) — Keep the two producer projections aligned and check a compact refit against its padded equivalent.
  - [Desktop results](../results/ajax-02/README.md) at `3250da1` — All 10 tests in `test_ajax_mlp.py` and all 125 PyTorch tests passed on each of CPU and CUDA (RTX 4070 Ti). All 371 standard-library tests passed on the worker. No skips were reported. The 48-weight block matched the padded refit. Both devices reported a maximum absolute error of 7.22562221747 against the original teacher.
- [x] **AJAX-03** [Estimate Ajax workspace before allocating tensors](ajax/03-memory.md) — Check the 12 GiB desktop plan for one block and bounded model streaming.
  - [Workspace estimates](../results/ajax-03/README.md) — All 14 tests in `test_ajax_memory.py`, 28 in `test_gpu_memory.py` and 389 standard-library tests passed with no skips. With separate raw and shifted moments, the estimated GPU peak was 8.25 GiB for both one block and 32 streamed blocks. With 8 GiB free and 1 GiB reserved, the plan was declined. AJAX-06 must compare measured peaks.
- [x] **AJAX-04** [Handle rank-deficient calibration explicitly](ajax/04-damping.md) — Refit on a declared positive shift and audit both raw and regularized loss.
  - [Desktop results](../results/ajax-04/README.md) at `d09d580` — All 10 tests in `test_ajax_damping.py` and all 135 PyTorch tests passed on each of CPU and CUDA (RTX 4070 Ti). All 389 standard-library tests passed on the worker. No skips were reported. The single-row refit gave raw loss 1/4 and shifted loss 3/2. The separate CUDA suite added to the optimizer handoff by PR #52 remains unverified for this revision.
- [ ] **AJAX-05** [Read one verified block with its LoRA updates](ajax/05-reader.md) — Load miniature Safetensors shards selectively and prove adapter equivalence before pruning.
- [ ] **AJAX-06** [Collect real Ajax calibration inputs](ajax/06-calibration.md) — Stream the gated activations for one chosen text block and verify teacher parity.
- [ ] **AJAX-07** [Compress one real Ajax MLP](ajax/07-one-block.md) — Measure a physically narrower block against the original and a padded refit.
- [ ] **AJAX-08** [Compare guarded Ajax pruning orders](ajax/08-candidates.md) — Measure when local lattice proposals beat sensitivity and survive nesting and storage casts.
- [ ] **AJAX-09** [Prune the Ajax text stack one block at a time](ajax/09-all-blocks.md) — Apply a common legal width with independent channel IDs and bounded storage.
- [ ] **AJAX-10** [Reload and evaluate compressed Ajax](ajax/10-reload.md) — Check stock offline reload, quality and inference cost against the original teacher.
- [ ] **AJAX-11** [Benchmark pruning plus quantization](ajax/11-quantization.md) — Measure incremental savings against matched quantization alone on the desktop.

## Milestones

| After | What a caller can do | Evidence |
|---|---|---|
| GLP-02 | Guard two proposed orders without a model framework | A strict improvement, an unreachable win and exhaustive checks on small paths |
| GLP-04 | Rank groups and reconstruct a layer without a lattice proposal | Exact weights, group interactions, empty and full masks |
| GLP-06 | Generate and guard a canonical proposal end to end | Both published examples, including a case where the baseline wins |
| GLP-07 | Execute a compressed two-layer network | Hidden width 3 to 1, weight count 12 to 4, explicit output and calibration checks |
| GLP-08 | Compare a recomputed greedy order with static and lattice orders | Exact crossing curves in E |
| GLP-11 | Evaluate a plan with shared scores and reverse sweeps | Direct parity and measured reconstruction call counts |
| GLP-15 | Compare supplied and restricted candidates after streaming calibration | Matched local report with timing, costs, acceptance and fallback |
| GLP-17 | Check local artifacts and define fair physical budgets | Rejected inputs and exact test cases for budget and retrieval metrics |
| GLP-21 | Evaluate a numerical guarded path | Matched exact fixtures, recorded uncertainty and cast checks |
| GLP-23 | Reload a smaller stock BERT locally | Physical tensor shapes and output parity against padded refits |
| GLP-25 | Evaluate a pretrained model | Reproducible, rights-cleared trial including negative results |
| GPU-07 | Optimize supplied orders and reconstruct requested budgets with PyTorch | CPU tensor parity with the exact reference and explicit device selection |
| GPU-12 | Assess whether the GPU saves preparation time | Paired CPU and CUDA timings, memory peaks and error checks |
| AJAX-07 | Narrow one real Ajax MLP | Executed shapes, held-out block error, parameter and memory measurements |
| AJAX-10 | Reload a smaller Ajax model offline | Stock reload, paired text quality, latency and throughput |
| AJAX-11 | Assess whether pruning adds value after quantization | Matched quantized runs with and without pruning |

## Shared contract

- Read [AGENTS.md](../../AGENTS.md) and [the exact fixtures](fixtures.md). Use `src/guarded_lattice_pruning/` and the test location in the prompt. Choose small ordinary functions and immutable tuples. Public names in the prompts are the initial interface. Reuse earlier work.
- Use only Python integers and `fractions.Fraction` for the reference calculations. Reject booleans and floating-point values where exact inputs are required. No epsilon ties. Use explicit errors for invalid inputs. Avoid mutating caller data.
- Group IDs are zero-based. A budget counts whole **deleted groups**. A rank-zero mask is empty. Record one loss for every rank through complete deletion. Use original IDs to break ties and preserve original column order in returned weights.
- The initial matrix path covers small, symmetric positive definite uncentered input moments, fixed bias and unrestricted consumer refits. Reject unsupported singular inputs explicitly. Keep zero-weight columns available as regressors. No silent damping or automatic removal.
- The eight-group cap applies to each exact enumeration, including each local window. It does not limit the number of groups in supplied orders, static plans or guard calls. The planner must remain usable in sensitivity-only mode when enumeration is unavailable. The phase gates in the [research roadmap](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/17-roadmap.md) remain separate from this small MVP.
- Keep exact comparisons and numerical decisions distinct. The numerical tasks use isolated optional backends. Preserve exact public functions and their standard-library tests.
- Follow [GPU-first development](../../AGENTS.md#gpu-first-development) for compute-heavy work in every sequence. Include the CUDA path and device checks in the same assignment as the feature.
- GLP-08 through GLP-17 use local fixtures with no installs or model downloads. GLP-15 includes bounded CPU profiling. The review tasks GLP-18 and GLP-22 need current provenance and advisory evidence. Respect their findings. For a required environment or input that is unavailable, state what is missing and leave the dependent task unchecked.
- GLP-23 uses a locally constructed model. GLP-24 only prepares the trial. GLP-25 requires actual approved inputs and permission for that experiment. The ordinary task prompt alone does not grant model acquisition, installation or data redistribution rights.

## Running the tests

From the repository root, use the standard-library suite with the source directory on the import path.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_*.py' -v
```

Run the focused command in the selected assignment and the full standard-library suite above. For GPU tasks and changes to the tensor optimizer follow the [device-specific test instructions](gpu/README.md#tests-and-handoff). For Ajax tasks follow the [Ajax test instructions](ajax/README.md#tests-and-handoff). For GLP numerical work, also run the first command below in the reviewed numerical environment. For GLP model integration work, run both optional suites in the applicable reviewed environments. These optional directories appear with their first tasks.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/numerical -p 'test_*.py' -v
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/models -p 'test_*.py' -v
```

Record actual nonzero discovery counts and outcomes. A required skip, missing profile, collection error or dry run cannot stand in for acceptance. Keep benchmarks out of ordinary unit-test discovery. A review task may document a substantiated hold, which remains binding for dependent execution.

## Handoff

Check only the completed ID and add its evidence beneath the checkbox in the same commit as the work. Report the ID, branch or commit, test results, remaining limits and the following unchecked ID in the selected scope. Stop there. Keep this list as the only progress record. If the change is awaiting merge, the next thread should recognize that work and avoid duplicating it.
