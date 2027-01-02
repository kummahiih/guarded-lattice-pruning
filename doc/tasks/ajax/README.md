# Compressing Ajax-9B with GLP

[Ordered queue](../README.md#ajax-9b) · [Contributor instructions](../../../AGENTS.md) · [Model export contract](../../09-models-and-export.md#export-contract)

In a new thread on the repository, say **“Implement the next Ajax task.”** For an unbound thread, copy this prompt each time.

```text
Implement the next Ajax task in kummahiih/guarded-lattice-pruning.
Read AGENTS.md first. Complete one unchecked AJAX task and its tests, then stop.
```

Select the first unchecked `AJAX-*` entry in the [queue](../README.md#ajax-9b). It is the only checklist. Check for an existing branch or PR for that ID, resume matching work and wait for integration before taking the next ID. The initial prerequisites are GLP-16, GLP-17 and GPU-07. The MiniLM trial and remaining GPU milestones can proceed independently.

## What each stage establishes

| Tasks | Question | Required evidence |
|---|---|---|
| [01](01-inventory.md)–[04](04-damping.md) | Can we represent, narrow and refit the right tensors within a desktop budget? | Synthetic metadata, tiny gated blocks, memory arithmetic and a singular calibration fixture |
| [05](05-reader.md) | Can we load one block and its adapter safely? | Generated local shards, a zero-deletion comparison and a bounded reader |
| [06](06-calibration.md)–[07](07-one-block.md) | Does one real Ajax block survive pruning? | An authorized calibration stream and a physically smaller block compared on held-out inputs |
| [08](08-candidates.md) | Do restricted lattice proposals improve on sensitivity at matched widths? | Paired raw and guarded curves, uncertainty, costs and failures |
| [09](09-all-blocks.md)–[10](10-reload.md) | Does the smaller model run after a stock reload? | One budget at a time, fresh-process parity, quality and resource measurements |
| [11](11-quantization.md) | Does pruning still help after quantization? | Matched unpruned and pruned quantized runs on the same runtime |

**AJAX-07 is the first real pruning result.** A useful negative result can close an experiment when its required measurements are complete. A synthetic pass, failed preflight or skipped run cannot stand in for a real measurement.

## Target and boundaries

- Use the published [Ajax-9B weights and their required adapter](https://huggingface.co/pewdsiepie/Ajax-9B) as the reference. Verify the exact revision and adapter configuration. A stock Qwen checkpoint or the Ajax backbone alone would change the experiment. Keep the uncompressed reference immutable.
- Begin with offline text inputs. Keep vision, the router, speculative decoding and external tool execution out of timed text runs. Preserve unrelated weights on export and account for any multi-token prediction (MTP) tensors explicitly. Never send prompts to services. Score any tool calls as inert structured data.
- The [Qwen3.5-9B configuration](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json) suggests 32 text blocks, 4,096 hidden and 12,288 intermediate channels. Use these as planning examples until verified against Ajax. Inspect the [stock implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) and [LoRA conventions](https://huggingface.co/docs/peft/package_reference/lora) at the reviewed versions. Links to moving pages are discovery aids only.
- Follow the [artifact rules](../../11-threat-model.md) and [dependency policy](../../12-dependencies.md). AJAX-01 through AJAX-05 require no pretrained weights. Use generated fixtures only in unit tests. Do not fetch models, datasets, executables or scripts, install packages, enable remote code or start an external experiment on the strength of the task prompt. Reuse existing authorization where it covers the exact inputs and operation.
- Keep acquisition separate from use. Before real runs require reviewed local artifacts, pinned revisions and hashes, model, adapter and data rights, a suitable execution environment and authorization for the run. Use offline, credential-free processes, a stock implementation and Safetensors inputs. Preserve the existing CPU, CUDA and model review records. An earlier synthetic BERT run does not approve an Ajax loader.
- Commit only code, generated miniature test cases, public identifiers, commands and aggregate results. Keep model files, private text, token IDs from real inputs, activations, calibration moments, caches, personal paths and device identifiers outside Git. Store any approved intermediate data privately with explicit size and retention limits.

## Numerical and resource contract

Use the [PyTorch backend](../../../src/guarded_lattice_pruning/torch_backend.py), [guard policy](../../10-experiments.md#when-comparisons-are-close) and [desktop memory plan](../gpu/README.md#desktop-memory-target). Keep optional imports isolated. Start with FP64 solves and explicitly audited storage casts. If using [GPU-10](../gpu/10-precision.md) for scores and curves, reserve room for full FP64 replay and report when it happens. Keep guard decisions separate from empirical held-out gains. Report the objective, effective damping, group IDs, retained width, numerical rechecks, fallbacks and actual device.

Only prune the intermediate axis of text MLPs. Use the same retained IDs in both producer rows and the refitted consumer columns. Match widths with [matched_budgets](../../../src/guarded_lattice_pruning/evaluation.py). Budget units are deleted groups. Release each layer's workspace before moving on. Use configurable limits, initially 10 GiB process VRAM, 20 GiB host RAM and 100 GiB temporary disk on the 12 GiB desktop. Record declined work. Memory estimates do not guarantee that allocations will succeed.

## Tests and handoff

Every assignment adds the test named in its prompt and runs the [full standard-library suite](../README.md#running-the-tests). Use the existing source layout. The optional Ajax suite starts with AJAX-05. Keep its discovery offline and small. Place real-model commands outside test discovery.

| Location | Execution |
|---|---|
| `tests/` | Standard library with site packages disabled |
| `tests_optional/torch/` | Synthetic tensor tests, CPU and the named CUDA device in the [desktop validation environment](../../results/gpu-02/desktop.md) when available |
| `tests_optional/ajax/` | Generated model or artifact fixtures in the applicable Ajax environment. Run the full torch suite as well when changing optimizer behavior. |

Run the full relevant optional suites from the repository root. Set `GLP_TEST_DEVICE` explicitly in device-aware tests. Fail a requested CUDA run if it cannot execute there. Run existing NumPy or BERT suites in their own environments when those components change.

```sh
GLP_TEST_DEVICE=cpu PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/torch -p 'test_*.py' -v
GLP_TEST_DEVICE=cuda:0 PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/torch -p 'test_*.py' -v
PYTHONPATH=src python3 -B -m unittest discover -s tests_optional/ajax -p 'test_*.py' -v
```

If validation needs the desktop, supply one copyable command block for the exact PR commit, using a separate worktree and the appropriate interpreter. Include focused and full checks, CPU and CUDA where relevant, and log the revision, versions, device class, counts, skips and failures. Reuse matching contributor results. Avoid repeating a desktop run for documentation-only changes. Keep the same assignment open while required evidence is missing and specify exactly what is outstanding.

For real runs include a reproducible, sanitized report under `doc/results/ajax-NN/` for that task. Separate measured results from estimates. Link the evidence under its ID in the queue, update only that checkbox when complete, and report the next Ajax ID. Use one task per PR.
