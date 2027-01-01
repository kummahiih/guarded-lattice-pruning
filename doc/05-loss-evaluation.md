# Refitted loss evaluation

[GLP design plans](README.md) · Phase 0 · 1 January 2027

The reductions below need independent verification against [Algorithms 3 and 4](03-published-algorithms.md). The [complexity estimates](07-complexity.md) separate shared setup from per-order work.

## A proposed triangular reduction for whole paths

**Proposed equivalences for proof and differential testing.** Work in raw coordinates with $H$ positive definite, including the agreed damping. Reverse the deletion order by groups, permute both inputs consistently, and write $H=LL^\top$ with $L$ lower triangular. Let $Y=WL$. At rank $r$, $p=d-br$ leading coordinates survive. Then

$$
L_H(Q_r)=\|Y_{:,p+1:d}\|_F^2,\qquad
V L_{1:p,1:p}=Y_{:,1:p}.
$$

The objective is $\|(W-\bar V)L\|_F^2$. The first $p$ rows of $L$ span exactly the first $p$ coordinates. Fit these exactly and sum squares of the remaining columns. Compute all losses by reverse cumulative sums without subtracting nearly equal total energies. This avoids $W^\top W$. The analogous QR of the design in this order can avoid forming normal equations. Non-full-rank QR needs rank-aware projection at each boundary.

### Reuse one baseline factor for many local alternatives

For a baseline window partition the **reversed** order into $T,C_0,A$ where $T$ is always retained and $A$ already deleted. Put $M=L_{CC}$ and $Z=Y_{:C}$. At an internal mask let $K=C_0\setminus R$ survive. The full loss reduces to

$$
L_H(A\cup R)=\|Y_{:A}\|_F^2+
\min_{V_K}\|Z-V_K M_{K,:}\|_F^2 .
$$

The first coordinates can always be matched because $L_{TT}$ is invertible. In particular $V_TL_{TT}=Y_{:T}-V_K L_{KT}$. The deleted coordinates cannot be matched. This argument retains the earlier deletions’ contribution to the teacher in $Z$.

For a new local reversed order $\pi$ compute a Householder QR, $(M_{\pi,:})^\top=Q R_0$. Thus $M_{\pi,:}=R_0^\top Q^\top$. Rotate $Z$ to $ZQ$ and take squared tail sums for every internal budget. Compare local tails directly when the base term is shared. For $t$ retained local columns solve against the leading $t$ square of $R_0^\top$, recover $V_T$ above and undo the permutation. Zero retained or deleted blocks use the empty convention.

**The two conditionings differ.** Generation conditions on earlier deletions $A$. Loss evaluation conditions on later survivors $T$. Never replace the original $D$ with norms of effective local weights. Do not silently drop the cross terms. With complete windows of width at most $h$ the incremental curve work is $O(dh^2+mdh)$ per alternative, after the dense baseline setup. Check every identity against fresh full refits before adoption.

### Cost of fitting versus cost of scoring

Per altered window, QR and rotating $Z$ cost $O(h^3+mh^2)$ and use $O(h^2+mh)$ temporary space. With $n/q$ disjoint windows, the ratios to the cubic and matrix-product parts of a fresh global curve scale respectively as $(h/d)^2$ and $h/d$. They say little about small-kernel launch costs. Test $h=8,32,64,128$ with batches across windows. Reuse $Y$ across proposals. Refits still require restoring coefficients on $T$.

When $m$ is large, tile output rows and accumulate losses, or compare the paper’s weight-Gram approach reused across many orders. For $m\ll d$, avoiding a second dense Gram is attractive. Preserve $H$ and factor in place on a copy where possible. Transfer scalar decisions in one batch per layer, avoiding host synchronization at every pivot.

## Low-rank alternative when a dense moment will not fit

**Research alternative.** This is an unverified GLP derivation from standard [Woodbury identities](https://gaussianprocess.org/gpml/chapters/RW.pdf#page=219). It targets narrow calibration designs or a validated low-rank representation. [WoodFisher](https://arxiv.org/abs/2004.14340) is related precedent for low-rank inverse updates in network compression. We make no novelty claim.

### A second curve evaluator

Suppose $H=A+ZZ^\top$ with strictly positive diagonal $A$ and $Z$ of shape $d\times k$. For ridge and $N\ll d$ use $A=\eta I$ and $Z=X^\top$, giving the exact damped problem. For a compressed sketch the represented matrix usually changes. Denote deleted and retained coordinates by $J,T$. Set

$$
K_T=(I+Z_T^\top A_T^{-1}Z_T)^{-1},\qquad B_J=W_{:J} Z_J .
$$

Substitution into the Schur complement suggests

$$
H_{J\mid T}=A_J+Z_JK_TZ_J^\top,\qquad
L_H(J)=\sum_{j\in J} A_{jj}\|W_{:j}\|^2+\operatorname{tr}(K_T B_J^\top B_J),
$$

$$
V=W_{:T}+B_J K_T Z_T^\top A_T^{-1}.
$$

Traverse the order in reverse so $T$ grows. Adding row $z^\top$ with diagonal $a$ would update $K$ by subtracting $(Kz)(Kz)^\top/(a+z^\top Kz)$. Remove $w z^\top$ from $B_J$ and update its Gram from the previous $B_J^\top w$, $w^\top w$ and $z$. Charge $O(mk+k^2)$ per coordinate. Take the trace at group boundaries. Recompute near the small-tail end or maintain accurately accumulated partial sums, since removing nearly equal terms can lose precision.

### Feasibility test

The curve costs $O(dmk+dk^2+k^3)$ with initialization and $O((d+m)k+k^2)$ extra storage beyond weights. One export costs $O(mk^2+mp_r k)$ given its state. Obtain static scores using the corresponding precision block from the full Woodbury expression, with $O(dk^2+dbk+db^2+mdb)$ work after the small factorization. For a subset, log determinant uses the diagonal term plus the $k$-dimensional determinant lemma. Keep the original weight norms in the scaled cost.

Prefer factor updates and residual checks over long explicit inverse recurrences. Rebase periodically. Dense kernels should dominate when $k$ approaches $d$. Test $k=64,128,256$ against the dense reference where possible. If a sketch is used only for nomination, rescore with the full moment. If the sketch is also the judge, label safety as sketch-only and assess raw held-out errors separately. An exact identity for a surrogate cannot validate the original objective.

---

[Previous · Filtration candidates and stage certificates](04-filtration-candidates.md) · [Plan index](README.md) · [Next · Guarded selection across multiple families](06-guarded-selection.md)
