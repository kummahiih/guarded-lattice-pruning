# Mathematical specification and Algorithms 1–5

[GLP design plans](README.md) · Phase 0 · 1 January 2027

The [publication and replay record](01-evidence.md) specify the verified scope. The edge policies below are proposed engineering choices.

## Fixed-bias reconstruction objective

For one fixed consumer let $X$ contain calibration rows divided by $\sqrt{N}$, $W$ have shape $m\times d$, $H_0=X^\top X$ and $H=H_0+\eta I$. Use uncentered moments. Subtract the same fixed output bias on both sides. A group mask $A$ deletes column indices $J=J(A)$ and retains $T$. Write $\bar{V}$ for the fitted weights padded by zeros on $J$.

$$
L_H(A)=\min_V\operatorname{tr}((W-\bar{V})H(W-\bar{V})^\top)
=\min_V\{\|X(W-\bar{V})^\top\|_F^2+\eta\|W-\bar{V}\|_F^2\}.
$$

With positive definite $H$, the normal equations give

$$
V=W_{:T}+W_{:J}H_{JT}H_{TT}^{-1},\qquad
L_H(A)=\operatorname{tr}(W_{:J}[(H^{-1})_{JJ}]^{-1}W_{:J}^{\top}).
$$

For positive column norms let $D_{ii}=\|W_{:i}\|_2$, $U=WD^{-1}$, $G=DHD$, $P=G^{-1}$. The equivalent loss is $\operatorname{tr}(U_{:J}P_{JJ}^{-1}U_{:J}^{\top})$. These inverse symbols specify solves. A scalar costs $1/P_{ii}$. A group costs the **whole trace** for its joint block. Summing scalar scores omits conditional interactions and output directions. The uncompensated block comparator uses $H_{JJ}$ in place of that inverse block.

### Required edge policies

- **Zero weights.** A zero column can predict a different column after refit. Keep it as a regressor by default in raw-space fitting. Disable the full scaled flag for that layer or isolate complete positive-scale groups for a declared restricted proposal. An opt-in preprocessing policy may drop structurally removable zero columns before fixing groups, baseline, denominator and moment. Never silently divide by an epsilon or split a coupled group.
- **Singularity.** With $\eta=0$ use an orthogonal projection with pivoted QR or SVD, a recorded rank convention and a deterministic minimum-norm fit. Dependent fits can agree on calibration and disagree elsewhere. Recompute singleton losses by projection. A pseudoinverse substituted into the precision-block formula is generally wrong. Reject an SPD-only flag when positivity fails.
- **Damping.** Reproduce the paper with $\eta=10^{-4}\operatorname{tr}(H_0)/d$ in raw coordinates. Add pseudo-observations $\sqrt{\eta} I$ with teacher $\sqrt{\eta} W^\top$. Zero trace requires a separate degenerate-input result. Adding $\eta I$ to $G$ instead weights raw changes by $D^{-2}$. Ordinary ridge on $V$ alone also changes the target. Report raw error alongside the guarded objective. A trainable intercept would require centering and refitting the bias as a separate protocol.

[Paper, §§2–4 and 6](https://certxiv.org/pdf/certxiv:2701.00007v1.pdf#page=3) • [Chapter, normalization and scores](https://github.com/kummahiih/python-lattice-filtration-equations/blob/main/doc/neural-compression.md)

### What price information misses

For scalar coordinates, ratios of a full determinant and its leave-one-out determinants recover all individual scores. Even a complete cost table can omit signs that interact with $U^\top U$. In Proposition 4, changing one output sign leaves both polygons and every individual score fixed while reversing the rank-two choice. Thus it is unsafe to accept a mask from a slope gap alone. For block sensitivities a determinant ratio measures a residual **volume**. It cannot replace the weighted trace.

Bind each loss to a model and site ID, original weights, mask, group map, preprocessing and calibration split, moment, damping convention and solver policy. Refuse comparisons with mismatched identities or missing ranks. A candidate may use a proxy. The judge must always identify the metric it actually used.

## Reconstructing Algorithms 1–4

Use $n$ disjoint groups of equal width $b$, $d=nb$. Index rank $r$ by **deleted groups**. The lattice rank is $br$. For any order $Q$, let $Q_r$ be the set of its first $r$ labels. Only the masks are nested. Every budget permits a new unrestricted fit.

### Algorithm 1 · Exposed masks and two orders

The marked group cost is $C(A)=\tfrac12\log\det G_{J(A),J(A)}$ with $C(\varnothing)=0$. Group marginal costs are sums of log prediction residual lengths. Diminishing increments imply submodularity. The paper prices a coordinate, using $C(A)-\lambda b|A|$. Pricing a group simply rescales the price for constant $b$.

Enumerate all subsets. Keep the lowest cost $c_r$ and a witness $M_r$ at each rank, replacing only on strict improvement. The pseudocode leaves enumeration order open. Use lexicographic combinations of fixed IDs, as in the grouped experiment’s tuple comparison. Push ranks in increasing order onto a lower hull stack. Pop middle $h$ of $a,h,r$ whenever

$$
\frac{c_h-c_a}{b(h-a)}\ \geq\ \frac{c_r-c_h}{b(r-h)}.
$$

This removes collinear interiors too. Retain the vertices. At a breakpoint the smallest and largest minimizing masks are the neighboring stages, with additional tied minimizers possible. Between breakpoints the exposed winner is unique. Append each set difference in increasing label order to get $F$. Interior refinements need not be stages. Sort once by $(L_H(\{i\}),i)$ to obtain $S$.

### Algorithm 2 · Guard between common cuts

Compute both complete curves. Cut where $F_r=S_r$ as sets, including 0 and $n$. Use the flag segment exactly when every strictly interior rank has $L_H(F_r)\le L_H(S_r)$, otherwise take the score segment. Ties pass. Check all ranks even if only one fit will be exported. Refit requested survivors.

### Algorithm 3 · Reverse elimination

Order raw $H$ and $W^\top W$ by $Q$, calling the results $R$ and $B_W$. Descend from $j=d$ to 1. **Before** discarding each group boundary $j=br$, record the entrywise inner product of the leading $j$ squares as $L_H(Q_r)$. Subtract $R_{<j,j}R_{j,<j}/R_{jj}$ from the leading remainder for a nonzero pivot. Discard zero residual pivots without division in exact PSD arithmetic. Set rank zero to zero. A tiny floating pivot needs a rank decision.

### Algorithm 4 · Projection including dependent predictors

Orthogonalize retained design columns in their supplied order, carrying the same projections on unit coefficient vectors. Keep nonzero pairs $(u,c)$ with $u=X_Tc$. Sum $cu^\top(XW^\top)/(u^\top u)$ for $V^\top$, using the augmented design if damped. Empty sum gives zero. This defines the exact reference. Use stable QR or SVD in numerics. [Published pseudocode](https://certxiv.org/pdf/certxiv:2701.00007v1.pdf#page=4)

### Ties and checks

Check that adjacent exposed witnesses are strictly nested and cover all labels. A tie for best rank witness may be resolved arbitrarily before hull construction because a strictly exposed vertex cannot have two distinct witnesses. If every cost has a validated absolute error at most $\epsilon$, a measured winner gap above $2\epsilon$ fixes that witness. The same threshold separates the ordinate from a chord interpolated between two measured ranks. Equality requires refinement or an explicit unresolved status. Sorting by a tolerance-dependent comparator can break transitivity.

## Algorithm 5 and its precise limits

Let $g_i$ mean $L_H(F_i)\le L_H(S_i)$. For two orders define $M_{AB}(i)$ as the greatest one-based position in $B$ of any member of $A_i$, starting at zero. Then $A_i\subseteq B_j$ exactly when $M_{AB}(i)\le j$. Build both position tables and running maxima once. Equal masks must use the same loss.

```text
u[0] = true                                      v[n] = true
for i from 1 through n
    u[i] = g[i] and (u[i−1] or M_SF[i−1] ≤ i)
for i from n−1 down through 0
    v[i] = g[i] and (v[i+1] or M_FS[i] ≤ i+1)
at every i choose F_i if u[i] and v[i], otherwise choose S_i
```

A passing tie chooses $F_i$. Emit prefix references and recover the new order from successive set differences. Once inclusion is known, subtract consecutive exact integer prefix sums of label IDs to recover each added label. Use the running maxima to prove inclusion, never a hash.

### What the proof buys

[Theorem 5](https://certxiv.org/pdf/certxiv:2701.00007v1.pdf#page=7) covers **any two nested orders** and a consistent reflexive, transitive loss comparison. Passing both scans is equivalent to membership of that flag mask in some safe path. Choosing all passing masks is itself safe and simultaneously best among safe two-mask paths. Algorithm 2 is feasible in this family. Neither selector needs a canonical proposal. Exact filtration is required to interpret the flag as visiting the canonical stages.

[Theorem 3](https://certxiv.org/pdf/certxiv:2701.00007v1.pdf#page=5) makes a uniquely greedy path rigid under all-rank dominance. Keep the static baseline. Run recomputed greedy separately, starting empty and choosing $\arg\min_{i\notin A}(L_H(A\cup\{i\}),i)$ after every refit. A tie broken by ID does not imply a mathematically unique minimum.

[Theorem 6](https://certxiv.org/pdf/certxiv:2701.00007v1.pdf#page=8) needs a uniform design comparison $\ell H\preceq H'\preceq uH$ with $\ell>0$. For fixed calibration fits it yields $\ell E'(Q_i)\le uE'(S_i,V)$ for any baseline fit. Actual dominance follows under the stronger $uL_H(Q_i)\le\ell L_H(S_i)$. A lost direction destroys the lower bound. No task, population, multi-layer or hardware guarantee follows.

**Important distinction.** For a single deployment size report the independent minimum among candidates too. For a sparse grid, link only those ranks and label the result grid-safe. Neither comparison is the published all-rank guarantee. In floating point the selector first guarantees a property of the supplied comparison data. The [numerical safeguards](10-experiments.md#when-comparisons-are-close) describe the checks required for fitted models.

### One reproducible regression target

With zero-based labels, $W=(1,1,1)$, $H_{00}=4$, $H_{11}=3$, $H_{22}=9$, $H_{02}=H_{20}=5$ and other off-diagonals zero, the flag is $(1,0,2)$ and the score order $(0,2,1)$. Their first step disagrees, so Algorithm 2 rejects the whole segment. Algorithm 5 can use the score singleton followed by flag pair $\{0,1\}$. This costs $38/9$ instead of 23. The output order $(0,1,2)$ is different from both candidates. This example tests a strict advantage within a tied entry block.

---

[Previous · Related work and baselines](02-related-work.md) · [Plan index](README.md) · [Next · Filtration candidates and stage certificates](04-filtration-candidates.md)
