# GLP task queue

**Goal** — turn a small, fixed feed-forward layer into a physically narrower, callable layer with refitted weights and an auditable choice of deleted channels. The first useful result is a guard over supplied losses. The reference MVP uses exact rational arithmetic and requires no package installation.

In a thread opened on this repository, say **“Implement the next task.”** In an unbound thread, say **“Implement the next task in kummahiih/guarded-lattice-pruning. Read AGENTS.md first.”**

## Ordered tasks

Each link is a self-contained assignment when read with the shared contract below. The first unchecked item is next. Each task builds on the checked items above it. Keep progress here so a new thread can recover it from Git. Use one thread at a time. Start the next one after the previous change reaches `main`, or name the same working branch in both threads.

- [x] **GLP-01** [Select safe segments](01-segment-guard.md) — take two orders and loss curves, return a nested order.
  - `test_segment_guard.py` passed all 14 tests. Full `unittest` discovery passed all 14 tests with no skips.
- [x] **GLP-02** [Find every feasible two-order improvement](02-two-pass-guard.md) — recover the paper’s strict gain from 23 to 38/9.
  - `test_two_pass_guard.py` passed all 9 tests, including 464 exhaustive cases. Full `unittest` discovery passed all 23 tests with no skips.
- [x] **GLP-03** [Refit one mask exactly](03-refit.md) — compute new weights and loss for one retained column set.
  - `test_refit.py` passed all 13 tests. Full `unittest` discovery passed all 36 tests with no skips.
- [x] **GLP-04** [Build a grouped sensitivity baseline](04-sensitivity.md) — produce a usable baseline order and every refitted prefix loss.
  - `test_sensitivity.py` passed all 12 tests. Full `unittest` discovery passed all 48 tests with no skips.
- [x] **GLP-05** [Construct the exact small flag](05-filtration.md) — return exposed masks and a deterministic refinement.
  - `test_filtration.py` passed all 13 tests. Full `unittest` discovery passed all 61 tests with no skips.
- [x] **GLP-06** [Compose the guarded planner](06-planner.md) — compare complete curves and return requested fits.
  - `test_plan.py` passed all 12 tests. Full `unittest` discovery passed all 73 tests with no skips.
- [x] **GLP-07** [Physically narrow a feed-forward network](07-compact-network.md) — calibrate on seven fixed rows, remove channels and run the smaller model.
  - `test_compact_network.py` passed all 10 tests. Full `unittest` discovery passed all 83 tests with no skips.

## Milestones

| After | What a caller can do | Evidence |
|---|---|---|
| GLP-02 | Guard two proposed orders without a model framework | A strict improvement, an unreachable win and exhaustive checks on small paths |
| GLP-04 | Rank groups and reconstruct a layer without a lattice proposal | Exact weights, group interactions, empty and full masks |
| GLP-06 | Generate and guard a canonical proposal end to end | Both published examples, including a case where the baseline wins |
| GLP-07 | Execute a compressed two-layer network | Hidden width 3 to 1, weight count 12 to 4, explicit output and calibration checks |

## Shared contract

- Read [AGENTS.md](../../AGENTS.md) and [the exact fixtures](fixtures.md). Use `src/guarded_lattice_pruning/` and `tests/`. Choose small ordinary functions and immutable tuples. Public names in the prompts are the initial interface. Reuse earlier work.
- Use only Python integers and `fractions.Fraction` for the reference calculations. Reject booleans and floating-point values where exact inputs are required. No epsilon ties. Use explicit errors for invalid inputs. Avoid mutating caller data.
- Group IDs are zero-based. A budget counts whole **deleted groups**. A rank-zero mask is empty. Record one loss for every rank through complete deletion. Use original IDs to break ties and preserve original column order in returned weights.
- The initial matrix path covers small, symmetric positive definite uncentered input moments, fixed bias and unrestricted consumer refits. Reject unsupported singular inputs explicitly. Keep zero-weight columns available as regressors. No silent damping or automatic removal.
- Only GLP-05's exhaustive generator has the eight-group cap. The planner must remain usable in sensitivity-only mode when enumeration is unavailable. The phase gates in the [research roadmap](https://github.com/kummahiih/guarded-lattice-pruning/blob/2f564f412d2ebc8485403a87ee2e8a3276e795dd/doc/17-roadmap.md) remain separate from this small MVP.

## Running the tests

From the repository root, use the standard-library suite with the source directory on the import path.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_*.py' -v
```

For the focused run, replace `test_*.py` with the task's named test file. The required tests must be discovered and pass. Include each task's status and evidence in the change that delivers it. Never maintain a separate “current task” pointer.

## After the MVP

Review [the next milestones](after-mvp.md) only after GLP-07. The reference network demonstrates a real shape change. Performance, pretrained-model quality, production readiness and any new formal claims still need independent evidence.
