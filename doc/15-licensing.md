# Licensing and project governance

[GLP design plans](README.md) · Phase 0 · 1 January 2027

## The names have different status

The [GLP repository](https://github.com/kummahiih/guarded-lattice-pruning) was public on 1 January 2027. Its [tree before the planning documents](https://api.github.com/repos/kummahiih/guarded-lattice-pruning/git/trees/ad440ca5ad3af2b1bbed1c401e43bc3794397fef) contained only the Apache-2.0 [LICENSE](../LICENSE).

On the same date, the [PyPI JSON lookup](https://pypi.org/pypi/guarded-lattice-pruning/json) returned “Not Found” for `guarded-lattice-pruning`. The [name normalization rule](https://packaging.python.org/en/latest/specifications/name-normalization/) also covers `guarded_lattice_pruning` and dotted variants. This suggests no visible distribution at inspection. It does not reserve the name or rule out a blocked, confusingly similar or pending name. Use the underscored Python import. Recheck before publication. No placeholder release or trademark clearance is implied.

## Rights ledger

| Asset | Proposed treatment |
|---|---|
| GLP source | Independently authored under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), author Pauli Rikula. Preserve patent, attribution, change and notice requirements for redistributed material. |
| Paper | Article record states [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite author, title, version, URL and changes when adapting text or figures. Write independent explanations of the algorithms. |
| Existing proof and experiments | [Lean root MIT](https://github.com/kummahiih/guarded-lattice-pruning-lean/blob/866414764a239ce77de14ea8d86f237bea8d4f58/LICENSE), [additional MIT notice](https://github.com/kummahiih/guarded-lattice-pruning-lean/blob/866414764a239ce77de14ea8d86f237bea8d4f58/LICENSES/third-party-MIT.txt) and [research root MIT](https://github.com/kummahiih/python-lattice-filtration-equations/blob/main/LICENSE) permit covered reuse with notices. Check file-level exceptions, upstream scripts and non-code assets. Prefer links, independently derived fixtures and new code. |
| Dependencies and published baselines | MIT, BSD, PSF and Apache code generally permit this plan subject to [license conditions](https://www.apache.org/legal/resolved.html). Audit vendored/native licenses separately. Exclude unknown grants, GPL and AGPL source from the Apache-only implementation. |
| Weights and data | A library license cannot relicense model parameters, tokenizer assets, datasets or derivations. Track model and data rights separately, preserve required attribution and mark changes. Default to local exports only. No bundling without explicit rights. |

## Files to plan, after review

Retain `LICENSE`. Add `NOTICE` only where applicable, plus `THIRD_PARTY_NOTICES.md` when needed. Use `README.md` for scope, claims, examples and negative findings, `SECURITY.md` for support and private reports, `CONTRIBUTING.md` for testing, rights and review, `AGENTS.md` for offline and no-download rules, `CITATION.cff` for software and paper credit, and `CHANGELOG.md` for user-facing changes. Include `pyproject.toml`, supported platform locks, a proof map, benchmark manifests and release evidence. Avoid treating repository license detection alone as legal clearance.

## Distribution boundary

The package should ship only GLP, synthetic fixtures and documentation. A model manifest identifies the source revision, modifications, licensing evidence and any third-party restrictions. Treat a compressed checkpoint as subject to review under the original weight terms. Separately check output rights, privacy and contractual limits for calibration and validation data. No model artifact should enter a public release or CI cache by default.

---

[Previous · CI, release security and disclosure](14-ci-and-release.md) · [Plan index](README.md) · [Next · Formal verification and correctness tests](16-verification.md)
