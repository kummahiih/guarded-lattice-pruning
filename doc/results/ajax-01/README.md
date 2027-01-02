# AJAX-01 · Ajax text block inventory

**Generated metadata passed. Real loading remains on hold.** The [inspector](../../../src/guarded_lattice_pruning/ajax_inventory.py) describes text blocks and LoRA targets without opening a weight file. The [fixture](../../../tests/test_ajax_inventory.py) uses opaque placeholders. No model, adapter or dataset was acquired.

## Source register

The following public pages were reviewed on 2 January 2027. The links track moving pages. All real revisions, file pins and rights decisions remain unresolved.

| Component | Public reference and license field | What still needs verification |
|---|---|---|
| Ajax backbone | [pewdsiepie/Ajax-9B](https://huggingface.co/pewdsiepie/Ajax-9B) lists `apache-2.0` and describes edits to the base weights. | Authenticate the exact full-size revision, file inventory, model configuration, conversion history and notices. |
| Required LoRA | The [Ajax card](https://huggingface.co/pewdsiepie/Ajax-9B#start) names `ajax-adapter`. The repository license field is `apache-2.0`. Separate adapter terms are unverified. | Pin the adapter files and their matching base. Check rank, alpha, scaling, orientation, full target list, exceptions and any prior folding. A server rank limit cannot establish training rank. |
| Upstream architecture | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) lists `apache-2.0`. Its [configuration](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json) is a planning reference. | Confirm Ajax's own layer count, hidden and intermediate widths, activation, attention variants, biases, ties, vision and multi-token prediction (MTP) keys. |
| Tool router | [pewdsiepie/Ajax-Router](https://huggingface.co/pewdsiepie/Ajax-Router) lists `apache-2.0`. | Separate model outside the text run. Its identity and rights would require a separate review before use. |

## Generated snapshot contract

Call `inspect_ajax_inventory(root, manifest_path, trusted_sha256=pin)` with an immutable staging tree and a separately authenticated manifest outside it. Use trusted parent directories. The [GLP-16](../../tasks/16-artifact-manifest.md) identity and inventory checks apply. The 64 KiB manifest uses `kind="ajax"`, one source and full revision for the bundled pair, license and review reference, explicit limits and an exact list of paths, roles, lengths and SHA-256 values. The limits below apply only to this inspection. The pilot model and dataset profiles retain their original rules.

| Role | Required path | Maximum per file |
|---|---|---|
| `config` | `config.json` | 64 KiB |
| `index` | `model.safetensors.index.json` | 1 MiB |
| `adapter_config` | `ajax-adapter/adapter_config.json` | 64 KiB |
| `tensors` | `tensors.json` | 2 MiB |
| `weights` | `model-NNNNN-of-MMMMM.safetensors` numbered from 1 through M | 8 GiB |
| `adapter_weights` | `ajax-adapter/adapter_model.safetensors` | 1 GiB |

Allow 1–64 numbered shards, at most 69 files and 32 GiB in total. Check regular files, links and exact lengths throughout. Read and hash only the manifest and four JSON documents. Reject duplicate keys, nesting beyond three levels, unknown fields and non-integer numbers.

The fixture uses a reduced, closed schema. Its paths and tensor namespaces are illustrative. No live configuration was passed to the inspector.

- The model config selects the stock Qwen3.5 conditional generation class and a SiLU text stack. Require gate and up matrices shaped `(intermediate, hidden)` and down shaped `(hidden, intermediate)` for every contiguous text block. Keep auxiliary vision, router and MTP names separate even when their suffixes resemble text projections.
- The index's `weight_map` must match every non-adapter name and shard in the generated `tensors.json` map. Each entry supplies `shard`, `dtype` and `shape`. Allow at most 8,192 descriptions, BF16/F16/F32, one to four axes and 262,144 elements per axis. The sum of tensor bytes must leave room for the eight-byte length and a positive header of at most 8 MiB per file.
- The adapter config binds the base source and revision. Require explicit full module names and exactly one pair of linear factors per target. For a matrix with shape `(out, in)`, require A shaped `(r, in)` and B shaped `(out, r)`. Record scale as the exact ratio `lora_alpha / r`. Reject transposition, unsupported overrides and unclaimed factors. Keep attention targets alongside MLP targets.

## Evidence and remaining checks

The two-block fixture has hidden width 4 and expansion 8. Block 0 has rank-two gate and query updates with scale 3/2. Block 1 has no targets in the base case. A separate case adds a down update to block 1 with A shaped (2, 8) and B shaped (4, 2). The isolation test blocks networking, framework imports and weight opens during inspection. A same-length payload substitution remains undetected by design and the returned inventory explicitly reports unverified payload hashes.

Run from the repository root with site packages disabled.

```sh
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_ajax_inventory.py' -v
PYTHONPATH=src python3 -B -S -m unittest discover -s tests -p 'test_*.py' -v
```

All 24 focused tests and all 356 standard-library tests passed on CPython 3.12.16 with zero skips. Full discovery also passed all 356 on CPython 3.13.5. A separate CPython 3.12.16 checkout combining the queue and implementation with `main` at `08d108e` passed 371 tests with zero skips, including the 15 MiniLM preflight tests.

Before loading any real artifacts, independently review rights, revisions, hashes and limits. [AJAX-05](../../tasks/ajax/05-reader.md) must verify payload digests, actual Safetensors headers, byte ranges, shapes, dtypes and active versus folded adapter parity on generated shards. A real run also needs approved stock loader and tokenizer versions, template and data review, a bounded offline environment and explicit run authorization under the [Ajax contract](../../tasks/ajax/README.md).
