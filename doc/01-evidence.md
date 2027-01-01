# Published results and verification scope

[GLP design plans](README.md) · Phase 0 · 1 January 2027

## Source and revision audit

The review on 1 January 2027 covered the [14-page paper](https://certxiv.org/pdf/certxiv:2701.00007v1.pdf), [article record](https://certxiv.org/abs/certxiv:2701.00007v1), [replay report](https://certxiv.org/objects/verifications/job-f9d866b177b5/RHQDIYPEEDHOICEASQ73BXN75O/report.json), [certified source](https://github.com/kummahiih/guarded-lattice-pruning-lean/tree/866414764a239ce77de14ea8d86f237bea8d4f58), [current research chapter](https://github.com/kummahiih/python-lattice-filtration-equations/blob/96629a2814bd37a6c89badbc0f76d4f5658d8205/doc/neural-compression.md), [experiments](https://github.com/kummahiih/python-lattice-filtration-equations/tree/96629a2814bd37a6c89badbc0f76d4f5658d8205/paper/neural-pruning) and relevant proof and experiment sources. The replay covers commit `866414764a239ce77de14ea8d86f237bea8d4f58`, with Lean 4.34.0.

The report records a kernel replay, standard axioms only, and no Python execution. The review matched **all 43 distinct names** in the [author’s mapping](https://github.com/kummahiih/guarded-lattice-pruning-lean/blob/866414764a239ce77de14ea8d86f237bea8d4f58/publication/guarded-lattice-pruning-lean-v1-claims.json) to the 259 entries in `checked_theorems`. The short `claims` array has 15 entries. The edition page reports 58 of 58 checks. These counts describe different lists. A page snapshot also showed a conflicting exploratory badge. The named job, its Merkle root and the edition’s detailed replay record support TCB-0 **for this revision and these declarations**. A kernel cannot judge the mapping from prose to statements.

The [Lean comparison to main](https://github.com/kummahiih/guarded-lattice-pruning-lean/compare/866414764a239ce77de14ea8d86f237bea8d4f58...1da93f8ffa3f04a7abc35879f7924eb28165aa58) changes publication tooling, citation and documentation, with no proof changes. Research main was [96629a28](https://github.com/kummahiih/python-lattice-filtration-equations/commit/96629a2814bd37a6c89badbc0f76d4f5658d8205). Recent closed work includes [405](https://github.com/kummahiih/python-lattice-filtration-equations/pull/405), [406](https://github.com/kummahiih/python-lattice-filtration-equations/pull/406), [407](https://github.com/kummahiih/python-lattice-filtration-equations/pull/407) and [408](https://github.com/kummahiih/python-lattice-filtration-equations/pull/408). GitHub returned no open issues or pull requests in either source project. The publication and literature search found no superseding pruning edition. Indexing can lag a same-day publication. This review makes no priority claim.

## What the MNIST experiments found

Five disjoint 4,096-image calibrations on frozen MNIST-8 used 16 groups of 16 features and the same damped fit. Four of 71 different-mask comparisons favored the flag on calibration, all at rank 11. **Zero** were reachable. The segment guard rejected all nine segments. At half width the [stored results](https://github.com/kummahiih/python-lattice-filtration-equations/blob/96629a2814bd37a6c89badbc0f76d4f5658d8205/paper/neural-pruning/results.json) give these means.

| Held-out measure | Flag | Static and both guards | Greedy |
|---|---:|---:|---:|
| Squared logit error | 29.946 | 20.935 | 20.994 |
| Top-1 accuracy | 98.248% | 98.380% | 98.370% |

Of 40 interior exposed-stage occurrences, 36 lost on held-out error and four tied. The eight-channel [scalar probe](https://github.com/kummahiih/python-lattice-filtration-equations/blob/96629a2814bd37a6c89badbc0f76d4f5658d8205/paper/neural-pruning/scalar.json) also returned the score path. Its local improvement at four deletions coincided with worse logit error. The paper’s MAC counts and small physical check leave end-to-end speed open. These are stored observations, with no independent reproduction here.

## What already exists in the research code

The [scalar research module](https://github.com/kummahiih/python-lattice-filtration-equations/blob/96629a2814bd37a6c89badbc0f76d4f5658d8205/src/lattice_filtration_equations/neural_pruning.py) already detects independent components. Its optional consecutive grouping zeroes cross-block entries to generate a proposal and uses the original full moment for scoring and refits. Keep that as an explicit comparator. Its scalar proposal blocks are distinct from the indivisible groups of the paper. The [grouped experiment](https://github.com/kummahiih/python-lattice-filtration-equations/blob/main/paper/neural-pruning/experiment.py) uses fresh dense mask factorizations and direct solves. The [reachability script](https://github.com/kummahiih/python-lattice-filtration-equations/blob/main/paper/neural-pruning/reachability.py) checks stored curves separately. None of these observations establishes scalability.

Keep the broader chapter’s results on normalized precision, cost information and slope gaps in a separate evidence register. The article’s named replay is the appropriate source for the narrower published claims.

---

[Plan index](README.md) · [Next · Related work and baselines](02-related-work.md)
