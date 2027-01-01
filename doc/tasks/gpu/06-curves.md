# GPU-06 · Obtain all prefix losses in one tensor pass

[Ordered queue](../README.md#gpu-optimizer) · [GPU contract and tests](README.md) · [Fixtures A–G](../fixtures.md)

**Prerequisite** — GPU-05. Use an approved PyTorch build. Run the portable tests on CPU and repeat on approved CUDA hardware when available. Report actual device coverage.

## Assignment

Implement the [proposed triangular evaluator](../../05-loss-evaluation.md#a-proposed-triangular-reduction-for-whole-paths). Reverse the deletion order by whole groups, permute both H and the columns of W consistently, factor H′ = LLᵀ and compute Y = W′L. Reduce the squared column energies in reverse and read suffix sums at p = d − br retained columns. Preserve rank zero and complete deletion without subtracting nearly equal totals.

Tile output rows when required, accumulating column energies across tiles before the suffix reduction. Factor once per distinct order. Provide a bounded way to reuse a factor for a requested fit or account for deliberate recomputation when streaming. Avoid one Python or CUDA dispatch per rank.

## Acceptance checks

- Match the exact `sweep_losses` and direct tensor refits at every rank of A and both C signs for every permutation. Include E, noncontiguous groups, multiple outputs, identity ties and explicit damping.
- Check zero loss at rank zero, total energy at full deletion, near-cancellation and monotonicity within recorded error. Do not clamp a material regression.
- Count one full factor per evaluated order, zero coefficient refits during scoring and bounded transfers. Compare tiled and untiled results. Distinguish empirical agreement from formal verification.

## Verify and hand off

Add `tests_optional/torch/test_torch_curves.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/torch -p 'test_torch_curves.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the outcome under GPU-06 in the main queue and follow [AGENTS.md](../../../AGENTS.md). Stop after this assignment.
