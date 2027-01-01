# Guarded Lattice Pruning design plans

**Phase 0 · Design review · 1 January 2027**

Proposed library by Pauli Rikula • Apache License 2.0 • `guarded_lattice_pruning`

For the next unit-testable step, use the [MVP task queue on main](https://github.com/kummahiih/guarded-lattice-pruning/tree/main/doc/tasks) and [repository instructions](https://github.com/kummahiih/guarded-lattice-pruning/blob/main/AGENTS.md). The queue is the single progress record across threads.

The [reference MVP validation report](results/reference-mvp/README.md) records the first executable checks, the saved MNIST replay, CPU measurements, and optimization priorities. The [diagnostics and logs](results/reference-mvp/diagnostics/README.md) include instructions for reproducing the results.

These design plans describe proposed interfaces and algorithms. Cost estimates are analytical. Historical numbers come from the [published evidence](01-evidence.md). The plans alone do not start implementation or simulations.

> **Recommendation.** Build a reliable structured refitting library with a separately measurable lattice experiment. Start with dense feed-forward layers, a static sensitivity path and an optional second order. Require the rank-by-rank guard to earn every departure from the baseline. Give users a sensitivity-only mode that avoids lattice work.

## What is worth testing

[Algorithm 5 in the paper](https://certxiv.org/pdf/certxiv:2701.00007v1.pdf#page=7) finds a nested path that attains the best feasible loss at every rank when choosing between two orders. The practical risk is that good alternatives cannot be reached without earlier losses. Compare a global flag with **short, conditional filtrations inside consecutive sensitivity windows**. Common endpoints let the selector return to the baseline often. Use a single full-layer objective to judge both. Internal boundaries restrict the search and may also hide improvements.

The first technical experiment should compare direct least squares, the published reverse sweep and the proposed triangular and window reductions on identical masks. The second should ask whether the lattice beats equally local, equally expensive non-lattice proposals. Only then invest in scaling the generator.

## Proposed decisions for review

| Decision | Default | Evidence that would change it |
|---|---|---|
| Product | Physically narrow linear chains and refit the consumer | No resource savings at measured quality |
| Research | Two-pass guard at every rank, static baseline | Deployment requires only one size or different costs |
| Numerical core | Python, NumPy reference, optional PyTorch fast path | Profiling identifies a dominant unsolved kernel |
| First model | MiniLM, uniform intermediate width | Missing artifact provenance, data rights or reload fidelity |
| Security | No installation approval yet | Reviewed platform locks, scanners, artifacts and isolation |

## Review guide

Start with the [published algorithms](03-published-algorithms.md) for the guarantees, the [candidate plan](04-filtration-candidates.md) for the research question, and the [roadmap](17-roadmap.md) for decisions that need review.

### Mathematics and research

| Plan | Review question |
|---|---|
| [01 · Published results and verification scope](01-evidence.md) | Which claims did the Lean replay cover, and what happened on MNIST? |
| [02 · Related work and baselines](02-related-work.md) | Which existing methods provide fair comparisons, and what reuse restrictions apply? |
| [03 · Mathematical specification and Algorithms 1–5](03-published-algorithms.md) | How are groups scored, weights refitted and all ranks guarded? |
| [04 · Filtration candidates and stage certificates](04-filtration-candidates.md) | When can a local proposal be certified as a global stage? |
| [05 · Refitted loss evaluation](05-loss-evaluation.md) | How could dense, windowed and low-rank calculations share work? |
| [06 · Guarded selection across multiple families](06-guarded-selection.md) | When can pointwise winners coexist on a nested path? |

### Engineering and evaluation

| Plan | Review question |
|---|---|
| [07 · Time and memory estimates](07-complexity.md) | What dominates calibration, candidate evaluation and export at realistic widths? |
| [08 · Architecture and proposed API](08-architecture.md) | What belongs in the core, and what should remain optional? |
| [09 · Hugging Face models and physical compression](09-models-and-export.md) | Which models come first, and how should smaller models reload? |
| [10 · Experimental design and numerical safeguards](10-experiments.md) | How would we test quality, resource savings, uncertainty and numerical reliability? |

### Security and release planning

| Plan | Review question |
|---|---|
| [11 · Threat model and model security](11-threat-model.md) | Which inputs cross trust boundaries, and when must a run stop? |
| [12 · Dependency assessment](12-dependencies.md) | Which direct and transitive dependencies need review? |
| [13 · Scanner review and artifact admission](13-scanner-bootstrap.md) | How should the scanner, its dependencies and the build environment be verified? |
| [14 · CI, release security and disclosure](14-ci-and-release.md) | How should isolated jobs, publishing, vulnerability reports and action pins be handled? |

### Governance and review

| Plan | Review question |
|---|---|
| [15 · Licensing and project governance](15-licensing.md) | Which rights and notices apply to software, weights, data and compressed artifacts? |
| [16 · Formal verification and correctness tests](16-verification.md) | How should published results map to operations, tests and new proof obligations? |
| [17 · Roadmap and open questions](17-roadmap.md) | What evidence would justify each phase or change the research direction? |
