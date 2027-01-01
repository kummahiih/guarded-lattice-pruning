# Filtration candidates and stage certificates

[GLP design plans](README.md) · Phase 0 · 1 January 2027

These proposals extend [Algorithm 1](03-published-algorithms.md). The [guard](03-published-algorithms.md#algorithm-5-and-its-precise-limits) evaluates each order against the same full-layer objective.

## A scalable experiment with local flags

**Design proposal, unverified.** Fix the objective, groups and static order $S$. Use disjoint consecutive windows of $q$ labels, initially $q=4,8$ and a capped study at 12. Let $h=qb$ be the maximum window width. Use scalar channels first. A group can instead be an indivisible hardware tile or a head. Choose $q$ under explicit arithmetic and workspace caps.

### Preserve the original geometry locally

At one window $C_0$ let $A$ be all earlier deletions and $T$ all later groups. Use coordinate indices implicitly. For $R\subseteq C_0$, price the contracted cost

$$
f_A(R)=C(A\cup R)-C(A)=\tfrac12\log\det (G_{C_0\mid A})_{RR},
\quad G_{C_0\mid A}=G_{C_0 C_0}-G_{C_0 A}G_{AA}^{-1}G_{A C_0}.
$$

One **forward** Cholesky of $H$ in order $S$ supplies each conditional block as $L_{CC}L_{CC}^\top$ after earlier columns have been eliminated. Apply the original scales on both sides. Compute Algorithm 1 inside the window and concatenate the refinements. Each common endpoint restores exactly the static mask. Use Algorithm 5 over the complete curves. A baseline cut may be artificial, and a global price may prefer later groups before earlier ones. Call this a **conditional window order**. Even exact local enumeration generally leaves global canonicity unknown.

### Spend extra work only where it can change a decision

1. Inspect marginal intervals and the [prefix witnesses](#a-sufficient-prefix-test). Prefer boundaries with strong evidence. Split large ambiguous regions by sensitivity rank under the cap, labeling artificial cuts explicitly.
2. Within each window compare the local flag, label-matched random permutations, conditional pivot scores, and the same number of adjacent swaps chosen by a refit-aware rule. Keep the two-order experiment separate for each challenger. Picking the best of many on calibration needs its own validation.
3. Test a half-window offset as a second complete order. Use the same baseline factors for another partition of contiguous baseline ranges. A permutation that moves labels across those fixed ranges requires a fresh global curve or a valid larger window.
4. Escalate to multiscale regrouping only if local order changes survive the guard and improve held-out quality. Report the fractions of exact exposures, ambiguous intervals, forced cuts and profitable non-exposed refinements separately.

**Expected failure mode.** Singleton sensitivity fixes the first strict move. A window of size two can only alter its interior step, and the first such window cannot improve on a strict first minimum. Correlation outside a window can matter more than local order. Measure sensitivity to boundaries and include global proposals where feasible.

### A deterministic pilot

Use increasing original IDs, $q=8$ and disjoint windows starting at rank zero. Cap enumeration at 256 subsets per window, including the empty set. Compare against a second partition offset by four only during discovery. Record all unresolved numerical ties. If a window cannot be evaluated safely, emit its static order. If the full reference curve fails validation, abstain from a guarded claim entirely. This fallback preserves the value of the conventional compression tool.

## Partial recovery with checkable evidence

The [forced-stages study](https://github.com/kummahiih/python-lattice-filtration-equations/blob/main/doc/forced-stages.md), [structural-recovery chapter](https://github.com/kummahiih/python-lattice-filtration-equations/blob/main/doc/structural-recovery.md), [finite price paper](https://certxiv.org/abs/certxiv:2612.00235v1) and [observation decisions](https://github.com/kummahiih/python-lattice-filtration-equations/blob/main/doc/observation-decisions.md) motivate a distinction. One mask may be exposed at different prices across compatible completions. A common separating price is a stronger sufficient test. Separate extrema may be incompatible. Integer-lattice recovery and cutoff-fiber decision trees do not directly certify real noisy neural moments.

### A sufficient prefix test

**Unverified GLP specialization of the [greedy base inequality](https://www.di.ens.fr/~fbach/submodular_fot.pdf#page=29).** For a proposed permutation $\pi$, assign $x_i=C(\pi_j)-C(\pi_{j-1})$ when label $i$ enters. A forward Cholesky gives each $x_i$ as the sum of log diagonal pivots for the group in $G$. For every subset $R$, diminishing increments give $x(R)\le C(R)$ by summing in the restricted order. Equality holds on each prefix $A$.

$$
\max_{i\in A} x_i/b < \lambda < \min_{j\notin A} x_j/b
\quad\Longrightarrow\quad
A\text{ uniquely minimizes } C(R)-\lambda b|R|.
$$

Indeed the modular lower bound is uniquely minimized there and tight there. A prefix maximum and suffix minimum test all boundaries in $O(n)$ after factorization. Convex averages of vectors from permutations sharing a cut remain tight at that cut. Try reversing inside windows. Record the order, group map, objective digest, interval bounds and separating price. Overlap is inconclusive. An ordinary floating-point gap is a diagnostic.

### Screening at a chosen price

For group $i$, every marginal lies between $a_i=-\tfrac12\log\det P_{ii}$ and $z_i=\tfrac12\log\det G_{ii}$, with block subscripts. If $z_i<\lambda b$, force it in. If $a_i>\lambda b$, force it out. Keep equality ambiguous. Contract the forced-in set, exclude forced-out groups, and enumerate the $t$ remaining labels only if cheap. Unique victory proves exposure for that price given validated bounds. Cache conditional blocks and price-independent observations. Rank unresolved queries by ambiguity reduced per measured factorization cost.

For endpoint masks independently proved exposed and nested, test the proposed reduction to the interval between them by contraction and restriction. Verify that every interior global minimizer at an intermediate price lies in that interval, and handle endpoint ties before claiming a complete subchain. Formalize these deductions first. A common-price certificate under uniform input bounds covers only the specified uncertainty set. It says nothing about a population beyond those bounds.

### Operational evidence levels

Use four labels in plans and reports. **Exact global** requires exhaustive exact comparisons or a complete certified chain. **Certified stage** requires a checkable witness for that mask only. **Exact restricted** states the family and conditioning on which it is exact. **Heuristic** includes sketches and ordinary floating candidates without rigorous gap evidence. Also record exhaustive floating enumeration separately as a computation method.

Independent exact components can interleave by slope. For weak blocks seek a validated sandwich $(1-\delta)\tilde G\preceq G\preceq(1+\delta)\tilde G$ with $\delta<1$. A size-$j$ principal log-volume then differs by at most $-j\log(1-\delta)/2$. This proposed bound follows by comparing eigenvalues after whitening. Treat it as unverified, and do not infer such a sandwich from tiny individual cross-correlations.

## Choosing a filtration algorithm

The following are design estimates. “Exact” requires valid arithmetic and comparisons. Let $a$ be a candidate block width in columns, $q$ its groups, $h=qb$, $t$ ambiguous groups, $s$ a sparsity or factor bandwidth, $I$ iterations and $M$ restricted masks. Local costs exclude the common dense guard unless stated.

| Method and assumption | Work and workspace | Boundary, hardware and expected crossover |
|---|---|---|
| Exhaustive principal minors, SPD | $T(n,b)$, $O(d^2)$ streamed | Exact oracle. Start at 8–12 labels. CPU exact rationals, batch equal sizes on GPU. Log diagonals avoid overflow. |
| Incremental Cholesky or Schur tree | $O(2^n b d^2)$, $O(d^2)$ for in-place bordering | Exact with validated pivots. Appending a block costs $O(a^2 b+ab^2+b^3)$. CPU tree for small $n$, GPU same-depth batches. Refactor after unstable downdates. |
| Principal sequence by maximal submodular minimizers | At most $2n-1$ calls, each $V$ determinant queries plus solver work, $O(d^2+S_{\mathrm{solver}})$ storage | Exact oracle model. Reuse factorizations when queries are close. CPU branching, GPU dense kernels. Only promising if $V$ and solver overhead beat enumeration. |
| Minimum-norm base via greedy chains | $O(I(d^3+n\log n))$ plus active-set solves, $O(d^2+In)$ | Exact minimum-norm levels encode prices for equal weights. Floating convergence can merge stages. Compare on medium $n$ with witnesses. GPU factors, CPU solver. |
| Exact independent components | Sum $T(q_i,b)$ plus $O(n\log n)$ merge, workspace largest square plus labels if streamed | Zero cross-block Gram and intact groups allow merging slopes, equal prices together. Strong crossover when every component is tiny. Weak coupling is approximate. |
| Forced sets and restricted masks | $O(n)$ screen with cached bounds, then conditioning up to $O(d^3)$ and $T(t,b)$, or $O(Ma^3)$ restricted work | Exact only after exclusion proof. Tiny ambiguous sets favor CPU. Batch on GPU. No inference from unresolved ties. |
| Conditional windows, hierarchical regrouping | $O(d^3+\lceil n/q\rceil T(q,b))$ per partition, $O(d^2+h^2)$ | Exact for local problems only. Use several scales, splitting ambiguous or correlated blocks under caps. Additional levels multiply work. |
| Low-rank plus positive diagonal $G\approx D_0+ZZ^\top$ | One-pass random sketch $O(Ndk+dk^2)$, $O(dk+k^2)$, determinant query $O(ak^2+k^3)$ | Determinant lemma on a $k$-square. Useful for $k\ll d$, broad spectral decay, GPU GEMM. Require residual checks and ridge. |
| Sparse precision factor or pivot surrogate | Banded factor $O(ds^2)$ and $O(ds)$ after ordering, single conditional chain $O(d^3)$ dense | Exact only for verified structure or marginals, respectively. Fill and threshold bias can erase savings. CPU sparse, batched GPU dense. |

[Principal decomposition](https://auai.org/uai2013/prints/papers/151.pdf) • [Randomized matrix methods](https://arxiv.org/abs/0909.4061) • [Submodular bases](https://arxiv.org/abs/1111.6453)

Define the pivot proxy by sorting or iteratively updating $\tfrac12\log\det G_{ii\mid A}$, with label ties. An adaptive alternative pairs nearby labels by large absolute normalized precision entries, splits weakly linked clusters and repeats at nested scales. A dense graph scan costs $O(d^2)$ before clustering. Restrict neighbors to avoid another square. Report missing crossings against small exact cases. Sparse precision must be SPD after approximation. Factor fill, sketch fitting and validation are part of preparation. If the judge also uses a proxy, its guarantee concerns only that proxy.

---

[Previous · Mathematical specification and Algorithms 1–5](03-published-algorithms.md) · [Plan index](README.md) · [Next · Refitted loss evaluation](05-loss-evaluation.md)
