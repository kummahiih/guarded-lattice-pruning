# Experimental design and numerical safeguards

[GLP design plans](README.md) · Phase 0 · 1 January 2027

This is a protocol for future work. The [published experiments](01-evidence.md) are the only results discussed here.

## An experiment that can give a negative answer

**Primary question.** At the same physical widths and calibration cost, does the two-pass path with a conditional lattice challenger improve held-out reconstruction over static refitting, and does it beat equally local non-lattice proposals? Use a second analysis for accuracy at a measured resource budget. Avoid tuning on final outcomes.

### Protocol

1. **Discovery.** Revisit both stored MNIST studies. Use small synthetic correlated, block-diagonal, singular and sign-flipped designs. On tiny real sublayers compare all masks and exact flags. Explore window size, damping, grouping, pivots, label refinements and failure conditions only here.
2. **Freeze.** Register the models, layers, data rights, deduplication, split hashes, seeds, objective, group IDs, window caps, candidate counts, hardware, thresholds and exclusions. Start with ten independent calibration draws where data allow, nominally 16,384 valid tokens or patch rows per draw. Vary sample size in discovery. Resample whole examples or documents, not adjacent tokens.
3. **Validate.** Select policies on a separate validation set. Match the retained dimensions and apply the same least-squares fit to all ranking ablations. Show published native recipes separately, including any compensation, training, calibration and hardware search budgets.
4. **Confirm.** Run the frozen designs on sealed final data once per planned draw. Distinguish single-site teacher-input tests, simultaneous multi-layer compression using frozen moments, and sequential calibration on changed activations. The latter requires new teacher passes and target definitions. A layerwise comparison does not compose into a network guarantee.

### Matched comparisons and data

| Item | Required record |
|---|---|
| Baselines | Original, stratified random permutations, block Frobenius magnitude, uncompensated energy, grouped Wanda adaptation, static, updated greedy/ZipLM local rule, small forward weak-submodular comparator |
| Lattice arms | Exact global for small $n$, exhaustive-floating with status, conditional windows, block and sketch variants. Raw orders, segment guard and two-pass separately. Include matched swaps and random windows. |
| Budgets | Delete 10, 20, 30, 40, 50, 60 and 75% of eligible channels. Unless grouped more coarsely, align retained width to eight. Round, deduplicate, record actual fractions, constraints and total resource costs. Never interpolate invalid heads. |
| Data | MiniLM can use rights-cleared retrieval such as [SciFact](https://huggingface.co/datasets/BeIR/scifact) with separately reviewed judgments. For SmolLM2 choose a cleared held-out prose corpus. Resolve [WikiText](https://huggingface.co/datasets/Salesforce/wikitext/raw/main/README.md) license inconsistencies first. [ImageNet](https://huggingface.co/datasets/ILSVRC/imagenet-1k) is gated and restricted. Use authorized training splits for selection, reserving labeled validation for final assessment. |

Select document-disjoint calibration data outside the final query and candidate corpus when possible. Never use a final corpus to estimate the calibration moment without disclosing a different, transductive protocol.

## Measurements and numerical safeguards

### Four separate outcome families

- **Fit.** Record the guarded objective, raw calibration and held-out MSE summed over outputs per observation, relative change and absolute difference against static. Freeze fit coefficients for held-out evaluation. Include distributions across layers and budgets.
- **Task.** Measure retrieval nDCG@10 and recall, top-1/top-5, or token-weighted perplexity as the exponential of total causal NLL divided by predicted tokens. Fix tokenizer, context, stride, BOS, padding, duplicate handling and image transforms. Report confidence intervals on NLL as well as perplexity.
- **Execution.** Count unique parameters and bytes on disk, MACs, peak RSS and allocator/device peaks for preparation and inference separately. Use the same backend, dtype, device, thread count, power settings, input shapes and batch grid. Start with 20 warm-ups, 100 synchronized timings and five fresh process runs in randomized paired order. Report cold load, p50/p95 latency, throughput, prefill and decode separately, cache sizes and the preparation time recovered per inference saved.
- **Selection.** Denominator for acceptance is distinct candidate masks. Count ties separately. For strict local wins report the fraction reachable and fraction selected, gain per accepted mask, lost gain under nesting and all-rank gain including zeros. Report undefined ratios when denominators vanish. Compare fixed-budget and all-rank paths.

Use a paired hierarchical or crossed bootstrap over calibration draws and shared held-out examples, retaining curves within each draw. Do not count tokens or reused images as independent fits. Report 95% intervals, one preregistered primary curve summary, multiplicity-adjusted secondary comparisons and per-seed traces. Explore the normalized precision $Q_{ij}=P_{ij}/\sqrt{P_{ii}P_{jj}}$, its condition number, slope and runner-up gaps, group correlations, output cosines, exposed-rank fraction and stage stability across draws. Test predictive associations on fresh layers or models.

### When comparisons are close

Use FP64 accumulation or audited pairwise accumulation, symmetric cleanup, finite checks, condition estimates, residual norms and a recorded rank tolerance. Disable reduced-precision matmul for audited scores. Gram formation squares design conditioning. Prefer direct design QR or SVD if unreliable. Never silently add jitter. Rerun all affected candidates and baseline on one declared metric.

Cache a single loss per identical mask. Where validated bounds exist, accept a distinct candidate only if its upper loss bound is at most the baseline lower bound. Refine ambiguous cases by stable direct refit, then veto unresolved choices and rerun selection. Heuristic tolerances alone give numerical evidence. A veto can sacrifice optimality over the original family. Never use a nontransitive “approximately less” comparator as a theorem hypothesis.

After casting, check the actual stored fits against the stored baseline at exported ranks. On failure veto that mask and recompute the path, or return the entire baseline. A cast can destroy least-squares optimality. Report exactly which ranks and numeric representation passed.

For ill-conditioned runs log smallest relative pivot, reciprocal condition estimate, symmetry error, refit equation residual and objective recomputation from raw held-back rows. Use a scaled backward-error threshold tied to dtype and dimension. A small residual alone cannot certify forward accuracy when conditioning is poor. Record hardware, driver, numerical backend, deterministic settings and differences in mask decisions as well as differences in losses.

---

[Previous · Hugging Face models and physical compression](09-models-and-export.md) · [Plan index](README.md) · [Next · Threat model and model security](11-threat-model.md)
