# Guarded selection across multiple families

[GLP design plans](README.md) · Phase 0 · 1 January 2027

[Algorithm 5](03-published-algorithms.md#algorithm-5-and-its-precise-limits) covers two orders. The following extension and example are unverified.

**Design extension.** Given $F_c$ candidate families including the baseline, construct a layered directed acyclic graph. At each rank deduplicate masks. Admit the baseline and only alternatives whose loss is no larger under the same objective. Join consecutive ranks by set containment. Keep only nodes reachable from the empty mask that can also reach the full mask.

## Three different questions

| Question | Procedure | What to report |
|---|---|---|
| Can a mask occur? | Forward and backward Boolean reachability | All feasible nodes, plus a witness path if requested |
| Which path optimizes a trade-off? | Minimize $\sum_r w_r L_r$ with fixed nonnegative weights by shortest path | The selected path and loss at every rank |
| Can all pointwise minima coexist? | Take each layer’s minimum over feasible nodes. Restrict to all tied minima and test connectivity again | A simultaneous witness, or explicit infeasibility |

For an aggregate objective, use $D_r(v)=w_r L(v)+\min_{u\to v}D_{r-1}(u)$ and store predecessors. Prefer the baseline then stable family and label IDs on aggregate ties. Keep the publication’s tie rule in two-pass mode. For different layer scales preregister normalization with a fixed positive denominator. Report per-rank regret relative to feasible minima.

## A four-column rational test case

**Unformalized example.** Let $W=(1,1,1,1)$, $D=I$, $H=P^{-1}$ and $P$ have diagonal one, with only symmetric off-diagonals $P_{13}=1/3$, $P_{24}=1/2$. Both two-by-two blocks are positive definite. All singleton losses are one. Label order breaks the tie. For a pair with off-diagonal $c$ the all-ones contraction of its inverse is $2/(1+c)$.

| Deletion order | Rank 1 | Rank 2 | Rank 3 |
|---|---:|---:|---:|
| Static 1, 2, 3, 4 | 1 | 2 | $5/2$ |
| Alternative 1, 3, 2, 4 | 1 | $3/2$ | $5/2$ |
| Alternative 1, 2, 4, 3 | 1 | 2 | $7/3$ |

All three paths pass. Ranks zero and four coincide. The winning sets $\{1,3\}$ and $\{1,2,4\}$ are incompatible. Choosing each cheapest mask would restore a deleted coordinate. This is a small Lean target, alongside a proof of the graph recurrence and its tie semantics. Treat these extensions as unverified conjectures pending formalization.

For permutations, maintain pairwise running maxima to test edges in $O(nF_c^2)$ time with $O(nF_c+F_c^2)$ state and backpointers. For arbitrary masks use bitsets and pay an additional $\lceil n/w\rceil$ word factor per comparison. Sparse budget grids and uneven costs need their own admissible edges and baseline definition.

---

[Previous · Refitted loss evaluation](05-loss-evaluation.md) · [Plan index](README.md) · [Next · Time and memory estimates](07-complexity.md)
