# Guarded Lattice Pruning

## When asked to implement the next task

Use [the ordered task queue](doc/tasks/README.md) as the single record of progress across threads. “Implement the next task” means one unchecked assignment, its tests and its queue evidence. A planning, status or review request does not start implementation.

Choose the scope from the prompt. All three use the same queue. Check prerequisites for the selected sequence.

| Prompt | Selection |
|---|---|
| Implement the next task | First unchecked entry in file order |
| Implement the next GPU task | First unchecked [GPU entry](doc/tasks/README.md#gpu-optimizer) after GLP-12. Read the [GPU contract](doc/tasks/gpu/README.md). |
| Implement the next Ajax task | First unchecked [AJAX entry](doc/tasks/README.md#ajax-9b) after GLP-16, GLP-17 and GPU-07. Read the [Ajax contract](doc/tasks/ajax/README.md). |

Match the task name regardless of capitalization. An explicit scope can start while unrelated tasks remain open.

1. Read the queue on the latest default branch, or on the shared working branch the user names. Verify that the checkout includes the completed prerequisites. Preserve unrelated work. If every entry in the selected scope is checked, report completion and stop.
2. Select the **first unchecked** ID in the selected scope. Read its linked prompt, shared contract, relevant fixtures and current tests. Announce the ID and expected result. Check branches and open pull requests for that ID, including work begun in another thread. Resume matching work when appropriate. If a finished change awaits integration, link it and stop. Never duplicate it or skip ahead.
3. Implement only that prompt. Use the existing review workflow. A branch and pull request should identify the ID. Keep the change reviewable and avoid unrelated refactors. Do not merge or publish a release as part of the one-task prompt.
4. Run the named focused tests and the [whole suite](doc/tasks/README.md#running-the-tests). Include any task-specific evidence. If a required input, approval, profile or test is missing, complete independent checks, explain the exact blocker, leave the entry unchecked and stop. Do not pass off skipped checks as coverage.
5. On success recheck the branch and queue for concurrent progress. Check only that ID in the same change as the work and tests. Add an indented evidence line naming the tests, actual counts, outcome and any required report. Leave every previous completion intact. No second progress file or current-task pointer.
6. Report the commit or branch, pull request if applicable, test outcomes, limitations and the next ID in the selected scope, then stop. State if the change is local or awaiting merge. Start another thread after integration or explicitly name the shared branch that already contains the change.

## GPU-first development

Across all task sequences, implement CUDA support in the first version of each new or extended compute-heavy path. This includes calibration, pruning, refitting, model inference and evaluation. Use CUDA for new desktop runs unless the user or a fixed measurement protocol specifies otherwise.

- Pass the selected device through every stage, including fresh model reload processes. Report the actual device. Fail clearly if a requested CUDA device cannot be used. Never silently switch to CPU.
- Reuse the optional [PyTorch backend](src/guarded_lattice_pruning/torch_backend.py) and its [precision and memory rules](doc/tasks/gpu/README.md#shared-contract). Batch work within the memory budget, keep large tensors on device and avoid per-example transfers or synchronization in inner loops.
- Keep an explicit CPU path for parity and reproducible baselines. Exact arithmetic, file handling and small control decisions can stay on CPU. Keep existing benchmark protocols intact and label GPU comparisons separately.
- Test the same fixtures on CPU and CUDA, checking results and actual tensor placement. Report missing CUDA coverage. Support speed claims with synchronized timings on the target hardware at matched quality.

## Scope and evidence

- Keep all Python package requirements in the root [requirements.txt](requirements.txt). Use that file for installation instructions.
- Use standard-library tests and fixed local fixtures by default. Keep the exact path independent of optional backends. Preserve the [reference results](doc/results/reference-mvp/README.md) as historical evidence. Write any new results separately.
- Follow the selected task's prerequisites. A reference to a design document is not authorization to install packages, trust a scanner, fetch model weights or datasets, run an external experiment, change CI or publish artifacts. Reuse approval already covering the exact action and inputs. Keep secrets, model files, private calibration rows and caches out of Git.
- Separate proof scope, exact tests, numerical evidence, calibration scores, held-out quality and hardware measurements. Report fallback and negative results. Never claim that a Python implementation has inherited a Lean proof.
- When giving commands that depend on a checkout, identify the repository and select the branch or commit explicitly. Leave active runs undisturbed.
