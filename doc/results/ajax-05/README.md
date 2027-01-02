# AJAX-05 · Selective Ajax block reader

**Generated shards only.** The [reader](../../../src/guarded_lattice_pruning/ajax_reader.py) returns one FP64 text MLP with the selected linear LoRA updates already folded. It does not instantiate a model or authorize loading a real snapshot.

## Inputs and verification

Use the [AJAX-01 manifest and file limits](../ajax-01/README.md#generated-snapshot-contract) for the bundled base and adapter. The manifest pin must come from an independent review. Keep the staging tree read-only under trusted parents from verification through the last tensor read. As in [GLP-16](../../tasks/16-artifact-manifest.md), concurrent writers are outside this trust boundary.

1. [Inventory inspection](../../../src/guarded_lattice_pruning/ajax_inventory.py) checks identities, exact roles, paths, links, metadata hashes, the index and tensor descriptions. For the generated schema, optional `rank_pattern` and `alpha_pattern` dictionaries may override positive integer defaults by **exact full target name**. Reject regex or suffix matching, transposition, unsupported scaling, unclaimed factors and inconsistent dimensions. The small-model profile is unchanged.
2. [Shard verification](../../../src/guarded_lattice_pruning/ajax_shards.py) streams every weight file through SHA-256 in chunks of at most 64 KiB, even for unselected blocks. Each header must fit 8 MiB, use eight-byte alignment and match the pinned payload size. Duplicate keys, unexpected metadata, gaps, overlaps, incorrect extents, dtypes and axes fail before native tensor access.
3. `plan_ajax_block` estimates tensor storage for CPU or CUDA. The reader counts one conservative whole-file mapping, one source tensor, three FP64 projections and the largest live FP64 factor pair. CUDA also needs a source transfer buffer, context, allocator and solver reserves. Set aside parser, Python and other process overhead in the memory policy. No temporary shard or merged checkpoint is written. A passing estimate cannot guarantee allocation.
4. `read_ajax_block` opens one shard at a time with `safe_open` and requests only the three projections and their factors. It transfers in the original BF16, F16 or F32 dtype and widens to independent FP64 storage on the selected device. For each target it adds `(alpha / rank) * B @ A` once in FP64 with autocast disabled. Nonfinite effective weights fail the read.

A caller with a reviewed synthetic environment can use the following interface. Supply the immutable staging directory, external manifest path, independently pinned digest, selected layer ID and an explicit FP64 `TorchPolicy`.

```python
from guarded_lattice_pruning.ajax_reader import read_ajax_block

block = read_ajax_block(root, manifest_path, block_id, trusted_sha256=pin, policy=policy)
gate, up, down = block.gate, block.up, block.down
```

The audit records source identity, verified file bytes, selected storage descriptions, actual output device and dtype, and the memory plan. Keep `audit.remaining` active in the full teacher, including attention targets in the selected layer. Never reapply `audit.folded` to these weights.

## Generated checks and environment

The [portable tests](../../../tests/test_ajax_inventory.py) use standard-library Python and tiny hand-framed shards. The [tensor tests](../../../tests_optional/ajax/test_ajax_reader.py) additionally require PyTorch and Safetensors in the **same reviewed interpreter**. They generate shards with `safetensors.torch.save` and need no Transformers, PEFT, Hub client, tokenizer or external model. Keep execution offline and credential-free.

The [desktop record](../gpu-02/desktop.md) covers Python 3.14.4 and PyTorch `2.16.0+cu132`. The desktop preflight found Safetensors missing. The [repository setup](../../../README.md#python-dependencies) includes both packages in [requirements.txt](../../../requirements.txt). Check that the resulting environment is approved for the generated fixtures before running them.

The zero-deletion test uses two base shards and one adapter shard. Seven tensors are selected for block 0. The gate uses rank two and scale 3/2, the down projection uses rank one and scale 2, and the up projection stays untouched. The test compares folded outputs with an independent activation-side application of A and B in FP64 at relative tolerance `1e-9` and absolute tolerance `1e-11`. It also checks that omitting or doubling the updates changes the answer.

The worker passed 30 inventory and shard tests and all 428 standard-library tests on Python 3.12.16 and 3.13.5 without skips. The optional Ajax suite stopped at import on the worker, which lacks PyTorch and Safetensors. CPU and CUDA tensor evidence remains pending.

## Before the first real run

| Required evidence | Outstanding checks |
|---|---|
| Snapshot identities | Authenticate the exact Ajax backbone and adapter revisions, their binding, file hashes, lengths, licenses and allowed uses. Confirm that the adapter has not already been folded. |
| Real schema | Reconcile actual shard keys, text and auxiliary namespaces, dimensions, ties, biases, all target names, scaling and overrides against the stock teacher. Review any schema extension separately. |
| Software | Pin the stock Qwen loader, Transformers, Tokenizers, tokenizer files and template, adapter implementation, Safetensors, PyTorch and CUDA libraries. Verify the installed artifacts, native dependencies, review status and offline controls. Loader and tokenizer versions for Ajax remain unresolved. |
| Data and authorization | Obtain approval for the specific local run and inputs. Freeze the block, valid-token rule, private replay inputs, disjoint splits, seeds, tolerances and retention limits. |
| Resources and parity | Recompute [AJAX-03](../ajax-03/README.md) with actual shapes, free memory and live model state. Measure GPU, host and disk peaks against the 10/20/100 GiB limits. Check teacher parity before pruning and assess the raw moment and declared damping on valid rows. |
