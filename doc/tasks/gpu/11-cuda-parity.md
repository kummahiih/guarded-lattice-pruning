# GPU-11 · Verify the optimizer on a real CUDA device

[Ordered queue](../README.md#gpu-optimizer) · [GPU contract and tests](README.md) · [Fixtures A–G](../fixtures.md)

**Prerequisite** — GPU-10. A real CUDA run in an approved environment is required for completion.

## Assignment

Create the explicit CUDA integration suite for the reviewed GPU build. Use fixed small fixtures and a bounded moderate layer. Run the same optimizer on CPU and CUDA in FP64, then audit FP32. Include streamed calibration, grouped scores, static and supplied orders, conditional windows, a small greedy case, both guards and reconstruction. Check device residency inside the numerical operations. An installed torch package or available GPU alone does not demonstrate execution.

Use a short device trace or counters to record kernels, data transfers, synchronization points and peak allocations. Warm the CUDA context before resetting peak counters. Include host-to-device input preparation and return of actual requested fits in one full run. Test an over-budget rejection with a deliberately low cap instead of inducing a real out-of-memory condition.

## Acceptance checks

- Fail the explicit suite on missing CUDA, unexpected CPU execution, missing coverage or a skipped required device check. Supply a copyable local command for an approved desktop when developing elsewhere. Keep the task open until the real run is recorded.
- Compare retained IDs, ordered losses, raw and optimized errors, exported coefficients and padded forward outputs. Use the FP64 tolerances on well-conditioned fixtures. Document each veto, fallback or decision difference.
- Save a concise reproducible summary under `doc/results/` with the tested Git revision, reviewed versions, device class, actual test counts, deviations, peaks and limitations. No private device UUIDs, hostnames, raw tensors or model files.

## Verify and hand off

Add `tests_optional/cuda/test_cuda_optimizer.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/cuda -p 'test_cuda_optimizer.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the outcome under GPU-11 in the main queue and follow [AGENTS.md](../../../AGENTS.md). Stop after this assignment.
