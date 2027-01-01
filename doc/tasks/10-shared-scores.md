# GLP-10 · Reuse one moment factor for group scores

[Queue and shared contract](README.md) · [Exact fixtures](fixtures.md) · [Test instructions](README.md#running-the-tests)

## Assignment

Add an exact scoring routine with the same order and label-indexed scores as `static_order`. Keep the direct version for comparison. Factor H once. For group coordinates J, solve for the necessary columns of the identity to obtain the principal block P_JJ of the raw precision H⁻¹. Solve with that block and compute the joint trace tr(W_J P_JJ⁻¹ W_Jᵀ). Avoid repeated full factorizations and unnecessary full inverse storage. Small block solves are allowed.

See [the fixed-bias objective](../03-published-algorithms.md#fixed-bias-reconstruction-objective). Use the raw-coordinate formula for zero-weight regressors. Keep the original label tie rule. Leave planner wiring for GLP-11.

## Acceptance checks

- Compare every score and order with direct deletion on A, both C signs, E, an eight-plus-group case, rational multi-output weights, a zero column and noncontiguous groups.
- On B deleting both coordinates as one group costs 6. The scalar scores sum to 3. Preserve that distinction.
- Check exact ties and reject invalid groups and non-SPD moments. Verify one factorization of the original moment per score vector and no calls to the direct refit. Count block solves separately.

## Verify and hand off

Use standard-library tests. Run the full suite after the focused check. Add `tests/test_shared_scores.py`.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_shared_scores.py' -v
```

Record the actual outcome under GLP-10 in the queue only after the required checks pass. Follow [AGENTS.md](../../AGENTS.md) and stop after this task.
