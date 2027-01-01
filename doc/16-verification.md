# Formal verification and correctness tests

[GLP design plans](README.md) · Phase 0 · 1 January 2027

Start with the [published algorithms](03-published-algorithms.md) and [recorded verification scope](01-evidence.md).

Use the [43-name claim file](https://github.com/kummahiih/guarded-lattice-pruning-lean/blob/866414764a239ce77de14ea8d86f237bea8d4f58/proof/Claims.lean) and [report](https://certxiv.org/objects/verifications/job-f9d866b177b5/RHQDIYPEEDHOICEASQ73BXN75O/report.json) as pinned references. Below, prepend `LatticeFiltration.` to module names. Every test is proposed. A passing test is evidence of agreement on specific inputs.

| Result and operation | Lean declaration family | Assumptions, executable check and boundary |
|---|---|---|
| Prop. 1, exact flag | `NeuralVolume.volume_submod` and `NeuralGroupFlag.group_flag` | Positive scaled residuals and monotone logarithmic transform. Compare hull to all chord inequalities and priced masks. Real log and geometric determinant interpretation are external. |
| Algorithms 3–4, curve | `NeuralRefit.schur`, `all_budgets`, `contraction` | Exact projections, including dependent designs. Compare all prefixes to independent rational fits, zero pivots, empty and full masks. Numerical rank is external. |
| Thm. 2, splice | `NeuralRefit.guarded_orders` and `NeuralCertified.prune` | Arbitrary valid orders for guard, positivity for generated flag. Check nesting, cuts and every baseline comparison. |
| Thms. 3 and 6 | `NeuralTransfer.rigid` and `held_out` | Unique extensions or uniform quadratic bounds. Enumerate small competitors. Include ties and loss of a design direction. No inference about task scores. |
| Prop. 4, witness | `NeuralWitness.gram`, `exposed`, `scores`, `pair`, `paths` and supporting arithmetic | Flip output sign. Flag rank two costs 2 or 6 against $50/21$. Cauchy–Binet identification is in the paper. |
| Thm. 5, two passes | `NeuralReach.crossing`, `reachable_iff`, `optimal`, `dominates_splice`, `Example.strict` and `NeuralCertified.pruneBest` | Exact ordered losses, valid permutations. Compare all safe paths, strict gain from 23 to $38/9$, and 7,199 synthetic patterns through five labels. |
| Prop. 7 and Thm. 8 | `NeuralCost.grouped_cholesky`, `update_count` and `NeuralScan.full_bounds`, `reach_bounds` with counting lemmas | Instrument scalar loop counts for tiny sizes. Bounds cover the specified arithmetic model, excluding timing and new fast paths. |

On rational inputs compare squared covolumes (Gram determinants) using $\det H_{JJ}\prod_{i\in J}\|W_{:i}\|^2$. Compare chord slopes by positive integer powers and cross-products. No logarithms or irrational norms are needed. Assert relabeling equivariance away from ties and deterministic restoration by original ID at ties. Cross-check raw and normalized losses, block updates, window QR, damping, negative inputs, CPU/GPU, serialization and changed downstream activations.

Version the spec, assumptions, test IDs, tolerances and revision for each public claim. Seek separate Lean declarations for the triangular and window identities, stage certificates, graph recurrence, counterexample and interval guard in the existing verification project. Keep the current certified revision immutable. A future replay must name the new commit.

---

[Previous · Licensing and project governance](15-licensing.md) · [Plan index](README.md) · [Next · Roadmap and open questions](17-roadmap.md)
