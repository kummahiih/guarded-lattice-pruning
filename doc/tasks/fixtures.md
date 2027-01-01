# Exact examples for the MVP

[Task queue](README.md) · [Published algorithm specification](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/03-published-algorithms.md)

These are fixed test expectations, derived from the paper or simple rational examples. They are not results of a run. Keep expected values independent of the functions under test.

## A · A switch the segment guard misses

Use singleton labels 0, 1, 2, one output with $W=(1,1,1)$, and

$$
H=\begin{pmatrix}4&0&5\\0&3&0\\5&0&9\end{pmatrix}.
$$

| Order | Rank 0 | Rank 1 | Rank 2 | Rank 3 |
|---|---:|---:|---:|---:|
| Static S = (0, 2, 1) | 0 | 11/9 | 23 | 26 |
| Flag F = (1, 0, 2) | 0 | 3 | 38/9 | 26 |
| Two-pass Q = (0, 1, 2) | 0 | 11/9 | 38/9 | 26 |

Singleton losses in label order are $(11/9,3,11/4)$. Only ranks 0 and 3 are common cuts. The segment guard must keep S. The two-pass guard can move from the score singleton to the flag pair. The minima of the scaled principal determinants by rank are 1, 3, 11, 33. Exposed ranks are 0, 1, 3. The flag pair is a refinement inside an edge.

At rank two, retaining column 2 gives the sole coefficient $1+5/9=14/9$. Verify the loss from the residual as well as from the coefficient. See [the paper, page 7](https://certxiv.org/pdf/certxiv:2701.00007v1.pdf#page=7).

## B · One refit and a non-additive group

Let $W=(1,1)$ and $H$ have diagonal 2 and both off-diagonals 1. Deleting either coordinate alone costs $3/2$ and leaves coefficient $3/2$. Deleting both costs 6. Their sum of individual scores is 3. With zero deletions the original weights are unchanged and the loss is zero.

## C · Same geometry, opposite decisions

Use zero-based labels, $W=(1,1,\sigma,1)$ for $\sigma=-1$ and $+1$, and

$$
H=\begin{pmatrix}1&0&1&0\\0&3&0&3\\1&0&3&0\\0&3&0&7\end{pmatrix}.
$$

Both signs give the same singleton scores $(2/3,12/7,2,4)$, the same static order $(0,1,2,3)$ and the same flag $(0,2,1,3)$. Every rank is exposed. At rank two the static loss is $50/21$. The flag costs 2 for the minus sign and 6 for the plus sign. Both guards should choose the flag in the first case and the baseline in the second. See [Proposition 4](https://certxiv.org/pdf/certxiv:2701.00007v1.pdf#page=6).

## D · An executable network

Use a three-input identity producer with zero bias, elementwise ReLU, then the consumer in A with output bias 5. Take these seven fixed input rows with the indicated multiplicities.

| Row | Copies |
|---|---:|
| (1, 0, 2) | 2 |
| (1, 0, 1) | 1 |
| (1, 0, 0) | 1 |
| (0, 1, 0) | 3 |

The **mean** of the post-ReLU outer products is $H/7$ for A. Orders and coefficients are unchanged. Losses are divided by seven. The two-pass model at two deletions keeps hidden ID 2, producer row $(0,0,1)$, consumer coefficient $14/9$ and output bias 5.

Its mean squared deviation from the original output on these rows is $38/63$. The static refit gives $23/7$. For a direct forward check, input $(0,0,9)$ gives 19 and $(0,0,-9)$ gives 5 in the compact network. Compare against the zero-padded **refit** for functional equality. The original network is the target for measuring distortion.
