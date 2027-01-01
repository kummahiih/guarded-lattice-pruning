# Beyond the reference MVP

[Active queue](README.md) · [Research roadmap](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/17-roadmap.md)

These are proposed follow-up prompts. They are outside the seven-task queue. After the reference review, select which work to activate and place it in the same ordered queue. Preserve completed entries. Each follow-up should retain GLP-01 through GLP-07 as regression coverage.

## Complete the reference comparison

- **Recomputed greedy comparator.** At every step evaluate all remaining one-group extensions by direct refit. Select the least loss and break ties by original ID. Verify every decision against independently enumerated extensions on [A and C](fixtures.md). Check that its loss curve matches direct refits on its chosen masks.
- **Reverse elimination.** Implement the paper’s Algorithm 3 with rational arithmetic and group-boundary contractions. Compare every rank against the direct GLP-04 curve for every order in A and C, including the two endpoints and a noncontiguous group case. Keep the direct route as the oracle.
- **Reference evidence.** Reconcile the complete published guard pattern count and the stored MNIST curves if reviewed local inputs are available. Record missing evidence explicitly. Do not count this small MVP as full [Phase 1 verification](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/16-verification.md).

## Prepare for a practical model

1. **Artifact admission.** Define a local manifest check with bounded sizes, full revisions and exact approved hashes. Unit-test duplicate paths, path traversal, prohibited file types, mismatched digests and over-budget files using local fixtures. Resolve the [scanner and dependency review](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/13-scanner-bootstrap.md) before installation.
2. **Numerical reference.** In an approved numerical environment, implement one FP64 refit and streaming moment collection. Check the exact fixtures and partition invariance of the moment. Record rank decisions, damping and raw error separately. Compare the direct and triangular curve evaluators in their own subsequent change.
3. **Local candidate.** Limit the challenger to conditional windows in the static order. Compare each window cost against the original determinant difference on small matrices. Keep all full-layer loss checks and label the proposal as restricted. See [filtration candidates](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/04-filtration-candidates.md).
4. **Physical FFN adapter.** In an approved framework environment, slice a tiny locally constructed BERT feed-forward pair and its biases. Verify stock save and offline reload in a clean process, retained indices, equal compact outputs and fewer stored parameters. No downloaded model is needed for this test.
5. **First pretrained trial.** Only after artifact and data admission, run the [MiniLM plan](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/09-models-and-export.md). Verify three stock-reloadable smaller widths, compare against static, and report actual size, memory, latency and held-out retrieval quality. Use the [evaluation protocol](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/10-experiments.md). Treat this as a separately authorized experiment.
