# Related work and baselines

[GLP design plans](README.md) · Phase 0 · 1 January 2027

## Which methods actually compete with GLP?

The closest comparisons select **whole structures** under a fitted layer objective. Let $C_d=O(Nd^2+d^3+md^2)$ denote one common dense preparation scale. Estimates below describe leading local work, excluding model evaluation, hyperparameter search and training. Code licenses refer to the repositories inspected, independently of papers and pretrained assets.

| Paper and code | Objective and approximate work | How GLP should use it |
|---|---|---|
| [Optimal Brain Surgeon](https://papers.nips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html) | Compensated deletion under a stationary quadratic task loss. Full inverse curvature for $p$ parameters takes $O(p^2)$ memory. | Mathematical antecedent. No reference package required. GLP’s layer reconstruction Hessian has a different scope. |
| [OBC](https://arxiv.org/abs/2208.11580) • [code](https://github.com/IST-DASLab/OBC) | Row-wise OBS for compression. Full serial paths can cost $O(md^3)$ with $O(d^2)$ working memory. | Reference only. No clear root license. Torchvision and checkpoint loading require review. |
| [SparseGPT](https://arxiv.org/abs/2301.00774) • [code](https://github.com/IST-DASLab/sparsegpt) | Shared inverse sequence, blocked approximate unstructured or N:M pruning, order $C_d$. | Apache-2.0, old Torch/CUDA examples. Separate sparse-kernel comparison only. |
| [Wanda](https://arxiv.org/abs/2306.11695) • [code](https://github.com/locuslab/wanda) | Per-weight absolute value times activation norm, $O(Nd+md)$ before sorting. | MIT. Independently aggregate squared scores within a channel, label this adaptation. Avoid its custom evaluation install. |
| [ZipLM](https://arxiv.org/pdf/2302.04089) • [repository](https://github.com/IST-DASLab/ZipLM) | Groupwise OBS elimination with weight and inverse updates, order $C_d$ plus serial choices. Also measures hardware costs, searches allocations and retrains. | **Primary comparator.** Matched damping and grouping give the same local deletion rule as recomputed greedy. Count once. Repository inspected contained README only. |
| [LLM-Pruner](https://arxiv.org/abs/2305.11627) • [code](https://github.com/horseee/LLM-Pruner) | Dependency-coupled structures, gradients and optional low-rank recovery. Cost includes backward passes and training. | Apache-2.0. Borrow grouping ideas. Whole-object serialization conflicts with the loader policy. |
| [SliceGPT](https://arxiv.org/abs/2401.15024) • [code](https://github.com/microsoft/TransformerCompression) | PCA-based rotations and residual slicing, $O(Nd^2+d^3)$ plus rotations per layer. | MIT. Separate wider architectural comparison. Rotated coordinates and residual adapters change the experiment. |
| [Data-efficient structured pruning](https://arxiv.org/abs/2203.04940) • [code](https://github.com/SamsungSAILMontreal/subpruning) | Forward weakly submodular explained-energy selection with refitting, $O(nr)$ gain queries for $r$ groups retained. | MIT root, bundled solver and data tooling need separate review. Implement a small independent forward comparator. |
| [FLAP](https://arxiv.org/abs/2312.11983) • [code](https://github.com/CASIA-LMC-Lab/FLAP) | Activation fluctuation scoring, mean compensation, $O(Nd+md)$ local statistics. | Apache-2.0. Separate the published bias correction from a fixed-bias ranking ablation. |

Also compare [Divnet](https://arxiv.org/abs/1511.05077), which samples diverse retained features using determinants, and [anytime group regression](https://arxiv.org/abs/1409.5495), which sequences features by predictive benefit. A fractional explained-energy bound can leave a large residual when the optimum residual is tiny.

## Lattice, curvature and solver precedents

### Quantization is a different experiment

| Method | Mathematical and computational overlap | Implementation boundary |
|---|---|---|
| [GPTQ](https://arxiv.org/abs/2210.17323) • [code](https://github.com/IST-DASLab/gptq) | Blocked nearest-grid weight compensation, scale $C_d$. [Birnick](https://arxiv.org/abs/2508.01077) explains the nearest-plane connection. | Apache-2.0, custom CUDA. Useful factorization ideas. |
| [QuIP#](https://proceedings.mlr.press/v235/tseng24a.html) • [code](https://github.com/Cornell-RelaxML/quip-sharp) | Hadamard mixing, block LDL and eight-dimensional codebooks. Cubic dense preprocessing plus encoding. | GPL-3.0 and native CUDA. No incorporation in Apache-only GLP. |
| [NestQuant](https://proceedings.mlr.press/v267/savkin25a.html) • [code](https://github.com/cookiedoth/nestquant) | Nested lattice codes for weights, activations and KV state. Fixed-block encoding is linear in elements per pass. | No clear root license, CUDA build scripts. Compare only under a total byte budget. |
| [WaterSIC](https://proceedings.mlr.press/v306/lifar26a.html) • [code](https://github.com/egorlifar/watersic) | Per-input rate allocation with successive interference cancellation. Dense factorization plus sequential encoding. | MIT, distributed Torch tooling. Rate bounds do not certify channel deletion. |

### Recent alternatives

[SlimGPT](https://arxiv.org/abs/2412.18110) motivates batched grouped Cholesky and approximate greedy removal. Verify any claimed official distribution before trusting it. [DarwinLM](https://arxiv.org/abs/2502.07780) adds evolutionary width selection and short training runs, with no clear root license in the [code](https://github.com/IST-DASLab/DarwinLM). [CoCurve](https://arxiv.org/abs/2607.17568) models interactions across modules with ablations and quadratic pair bookkeeping ([MIT](https://github.com/GongZhiren/CoCurve)). [ROSE](https://proceedings.mlr.press/v328/su26a.html) reorders SparseGPT decisions ([Apache-2.0](https://github.com/mingluo-su/ROSE)). [KronQ](https://arxiv.org/abs/2607.07964) adds output-gradient curvature and $O(m^2)$ storage ([Apache-2.0](https://github.com/Intelligent-Computing-Lab-Panda/KronQ)). Keep backward passes, search, training and distributed code out of the first comparison. These studies motivate testing interactions and order effects. Some are recent preprints.

### Can a solver replace enumeration?

[Nagano and Kawahara](https://arxiv.org/abs/1309.6850) decompose a principal sequence by querying the maximal minimizer at the chord price, then recursing on strict splits. Shift by a modular term for monotonicity and shift the price consistently. The [2026 SFM preprint](https://arxiv.org/abs/2610.25403) reports soft-$O(n^2\,\mathrm{EO}+n^3)$ per minimization. A dense determinant query can cost $O(d^3)$. [Parametric line search](https://arxiv.org/abs/2603.08672) uses integrality for exact recovery, which arbitrary log costs lack. Generic log determinants have no assumed graph-cut encoding.

[SubmodularMinimization.jl](https://github.com/edwinlock/SubmodularMinimization.jl) is a Fujishige–Wolfe implementation, AGPL-3.0 with a Julia runtime. [Submodlib](https://github.com/decile-team/submodlib) is MIT with native bindings and [logdet](https://submodlib.readthedocs.io/en/latest/functions/logDeterminant.html) maximization tools. Neither is a drop-in exact priced minimizer. Use the algebra and independent tests. Compare specialized conditional variances, block updates and verified lower bounds before introducing any solver dependency.

### A fair comparison

Use equal deletion sets when comparing different evaluators, and equal allowed widths, calibration rows, budget grids and refits when comparing orders. For native external recipes measure the full pipeline and match actual resource use. Training-assisted, quantized and sparse-kernel results belong on separate resource curves. A ranking that changes only individual weights cannot claim the speed benefit of a smaller dense matrix.

---

[Previous · Published results and verification scope](01-evidence.md) · [Plan index](README.md) · [Next · Mathematical specification and Algorithms 1–5](03-published-algorithms.md)
