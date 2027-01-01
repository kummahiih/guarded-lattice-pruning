# GLP-07 · Physically narrow a feed-forward network

[Queue and test command](README.md) · [Fixture D](fixtures.md) · [Physical shape rules](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/09-models-and-export.md)

## Prompt

Deliver the reference MVP with a small, callable, two-linear-layer network using plain tuples and a ReLU between layers. Accept producer weights and bias, consumer weights and bias, local calibration rows and a deletion budget. Add `tests/test_compact_network.py`. Keep this adapter small and separate from the planner.

Form the uncentered mean outer product of the **post-ReLU** vectors using exact arithmetic. Call GLP-06 with singleton hidden groups. Keep only the selected producer rows and matching bias entries. Replace the consumer with its compact fitted columns in the same retained order and preserve its bias. Return the compact network plus the plan for inspection. The forward operation must use the reduced matrices without a runtime mask or a reference to the original network.

## Acceptance tests

- Use D. Check the moment equals A’s H divided by seven. Also test a negative preactivation separately to distinguish collection before and after ReLU.
- The two-pass budget-two result has width one, producer shape (1, 3), one producer bias, consumer shape (1, 1), consumer bias 5 and retained ID 2. Weight count drops from 12 to 4, excluding biases.
- Check outputs 19 and 5 on the two held-out inputs in D. Compare compact outputs against an independently zero-padded refit on all seven calibration rows. Measure exact mean squared deviation from the original as 38/63, versus 23/7 for static.
- At zero deletion the model is unchanged. For a separate nonzero producer-bias case verify the retained bias follows its row. Reject empty calibration, incompatible dimensions and zero remaining width at this executable boundary. Preserve the original network.

Document a minimal call, expected shapes and the distinction between refit fidelity and task performance. Do not claim a latency gain or pretrained-model support. Run the focused file and full suite. Record completion in the [queue](README.md), summarize the seven tasks and stop at the reference MVP.
