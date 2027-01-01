# GPU-02 · Review the optional PyTorch and CUDA environment

[Ordered queue](../README.md#gpu-optimizer) · [GPU contract and tests](README.md) · [Fixtures A–G](../fixtures.md)

**Prerequisite** — GPU-01. Standard library only for code and tests.

## Assignment

Extend any existing [profile review](../18-numerical-profile.md) for a minimal optional PyTorch optimizer. Assess the exact CPU test environment and CUDA target separately. Use the [scanner bootstrap](../../13-scanner-bootstrap.md) and current official evidence for the interpreter, torch build, NVIDIA driver, CUDA runtime, cuBLAS, cuSOLVER and any other native or transitive components actually present. Record artifact identity, hashes, source, ABI, platform, licenses, advisory dates, provenance and holds. Reuse an adequate review without duplicating it.

Add a standard-library consistency check over local profile records. A GPU-capable torch build can also supply the CPU reference. No Transformers or downloaded models are needed for numerical optimization. Keep unreviewed binaries and scanners unexecuted. Do not install packages as a side effect of this task.

## Acceptance checks

- Test a complete miniature profile and reject missing native dependencies, unverified hashes, mismatched driver/runtime evidence, ambiguous wheel origins, unresolved high-risk findings and expired exceptions.
- Distinguish CPU permitted, CUDA permitted, and missing evidence for each. Check the actual target separately from the sample. Record sources, snapshot dates, unknowns and the next action for any hold.
- A supported review outcome may be a hold. Mark a dependent execution task complete only with an applicable reviewed environment. Leave the base requirements unchanged.

## Verify and hand off

Add `tests/test_gpu_profile.py` and run the focused check.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_gpu_profile.py' -v
```

Run the [applicable full suites](README.md#tests-and-handoff). Record the outcome under GPU-02 in the main queue and follow [AGENTS.md](../../../AGENTS.md). Stop after this assignment.
