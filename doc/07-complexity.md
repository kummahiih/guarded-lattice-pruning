# Time and memory estimates

[GLP design plans](README.md) · Phase 0 · 1 January 2027

## Work and memory by operation

$N$ counts unpadded observation rows, $d=nb$ input coordinates, $m$ consumer outputs, $n$ groups, $b$ columns per group, $k$ sketch rank, $B$ distinct exports, $p_r=d-br$ survivors. Use $c$ rows per chunk. Storage below counts scalar elements unless noted. One multiply-add costs two operations. The pass through the teacher is model-dependent.

| Stage | Work for one layer | Additional live storage |
|---|---|---|
| Collect calibration | Teacher forward plus $O(Nd)$ hook reads per collection pass | $O(cd)$ buffer, or $Nd$ if cached |
| Uncentered moment | Full GEMM $2Nd^2$, symmetric update about $Nd^2$ | $d^2$ dense, $d(d+1)/2$ packed if supported |
| Norms and normalization | About $2md$ for squared norms, $d$ roots, $md$ for $U$, $2d^2$ for $G$ | $d$ scales if applied lazily |
| Cholesky | $d^3/3+O(d^2)$ | $d^2$ if input preserved |
| Static group scores | $O(d^3+db^2+mdb)$ including precision blocks, then $O(n\log n)$ sorting | Factor plus $O(db+b^2)$ tiled solves |
| Exhaustive flag | $T(n,b)$ below plus extraction, logs, minima and hull | $O(d^2+n^2)$ with streamed masks |
| Reference curve | $2md^2$ once for weight Gram, then $J$ below per order | $O(d^2)$ per active sweep |
| Triangular curve | $d^3/3+md^2+O(md)$ per order with triangular multiply | $O(d^2+md)$, $m$ tileable |
| Segment or two-pass | $O(n)$ after curves, including inverse positions | $O(n)$ |
| Refit | Fresh $p_r^3/3+2mp_rd+2mp_r^2$ or reused triangular solve $mp_r^2$ | $p_r^2+mp_r$ fresh, $mp_r$ reused |
| Export | $\Theta(\sum_r E_r)$ tensor copy and write for $E_r$ total model elements | One shard plus live model if streamed |

For static scores factor $H=LL^\top$, solve $LZ=I_{:J}$ and form $Z^\top Z=(H^{-1})_{JJ}$ by group. Never refactor $H$ per group. For greedy after each removal $J$, update surviving precision $K_{TT}-K_{TJ}K_{JJ}^{-1}K_{JT}$ and weights $W_T-W_JK_{JJ}^{-1}K_{JT}$, using current $K,W$. Score every remaining block again. Summing dense updates and rescoring yields $O(d^3+md^2+d^2b)$, $O(d^2+md)$ space, $n$ serial decisions. Recheck drift periodically.

The [paper’s charged schedule](https://certxiv.org/pdf/certxiv:2701.00007v1.pdf#page=9) lies between $\mathcal{D}/24$ and $12\mathcal{D}$ for $\mathcal{D}=(N+m)d^2+2^nd^3+md\sum_r p_r$. Its kernels are

$$
T(n,b)=\frac{2^n}{24}\{b^3 n^2(n+3)+3b^2n(n+1)+2bn\},\quad
J=3\sum_{j=0}^{d-1}j^2+2b^2\sum_{r=1}^n r^2 .
$$

This is a schedule bound. Boolean work, memory traffic, rational bit growth, latency and the proposed fast path are outside it.

## Where the costs become material

**Planning arithmetic, never timings.** Take $N=16{,}384$, full GEMM, one consumer at a time. Billion operations are decimal. Memory is shown in MiB. The working example budgets three full squares and two $m\times d$ arrays in FP64. Extra permutations, allocator reserves, activations, model and BLAS workspaces can push actual peak higher.

| Input / output | One FP32 / FP64 square, MiB | Working MiB | Moment, Gop | Cholesky, Gop | One curve, Gop |
|---|---:|---:|---:|---:|---:|
| 768 / 768 | 2.25 / 4.5 | 22.5 | 19.33 | 0.151 | 0.604 |
| 1,536 / 384 | 9 / 18 | 63 | 77.31 | 1.208 | 2.114 |
| 3,072 / 768 | 36 / 72 | 252 | 309.24 | 9.664 | 16.91 |
| 4,096 / 4,096 | 64 / 128 | 640 | 549.76 | 22.91 | 91.63 |
| 11,008 / 4,096 | 462.25 / 924.5 | 3,461.5 | 3,970.70 | 444.64 | 940.97 |

A curve includes its reversed factorization. Dense multiplication by a triangular matrix stored as dense can cost $2md^2$ instead of $md^2$. The baseline needs an additional factor or solves to compute static scores **before** its order is known. Local flags add one forward factor in that order. Releasing factors between phases may require recomputing one for export. Count those passes.

### Seven exports

Round deleted channels to the nearest multiple of eight, breaking half ties toward fewer deletions. At width 1,536 the seven surviving widths are 1,384, 1,232, 1,072, 920, 768, 616 and 384. For $m=384$ the seven triangular refits cost roughly **2.51 Gop**. Consumer weights alone total 9.34 MiB FP32. At 11,008 / 4,096 those figures become **1,375.91 Gop** and **713.75 MiB**. These assume reusable factors or equivalent block solves and exclude all other model tensors. Writing seven full models also copies embeddings and unmodified layers seven times.

### Choosing the crossover experiments

For $q=8,b=1$, fresh local enumeration uses 9,984 charged operations per window and 1,916,928 at width 1,536. With $b=8$ it uses 95,846,400 across that width. At $q=16,b=16$ a **single** window costs 54,974,742,528. Tiny matrix dispatch may dominate even when flop counts look favorable. Compare wall time for grouped batches against static plus one more global curve.

For $k=128$ a $d\times k$ factor plus $k^2$ core at 11,008 costs 10.875 MiB FP64. Dense calibration still costs the full amount if the sketch generates candidates only. A 3.38 GiB working estimate is a reason to gate wide-layer runs by measured free memory. It is not a consumer-GPU feasibility claim.

### Streaming and inference passes

If memory can hold $\sum_\ell d_\ell^2$ statistics, collect all selected teacher sites in one traversal. Otherwise group sites by capacity or propagate cached block inputs, recording pass count and storage. For $c=256$ and $d=11{,}008$ one FP32 chunk is 10.75 MiB. Replaying a full teacher for every site can dominate all savings. Capture already computed activations on-device, reduce there and move only the final statistic when safe. Separate preparation memory from inference memory. Across budgets share orders, moments and curves. Each physically distinct exported model still requires a real evaluation.

---

[Previous · Guarded selection across multiple families](06-guarded-selection.md) · [Plan index](README.md) · [Next · Architecture and proposed API](08-architecture.md)
