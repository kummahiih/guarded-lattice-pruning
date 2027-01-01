# Hugging Face models and physical compression

[GLP design plans](README.md) · Phase 0 · 1 January 2027

All proposed trials require the [model admission checks](11-threat-model.md#hugging-face-model-admission-policy). All model references and hashes are review evidence only.

## The first three model trials

The following public repositories advertised Apache-2.0 and single Safetensors files at review time. The revision strings are observed candidates. Revalidate each file list, digest, card, configuration, tokenizer and license at the **same immutable revision** before acquisition. None has been approved or run here.

| Candidate and stock class | Shape and local experiment | Scale and main caveat |
|---|---|---|
| 1 • [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/main) • [BertModel](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/raw/main/config.json) | 6 blocks, hidden 384, FFN 1,536, 12 heads. Start with one site, then all six. Preserve masked mean pooling and L2 normalization. | [90.9 MB](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/model.safetensors), about 23M weights. Evaluate retrieval nDCG@10 and recall. [Card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) truncates at 256 word pieces. |
| 2 • [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/main) • [LlamaForCausalLM](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/raw/main/config.json) | 30 blocks, 576 hidden, 1,536 gated, 9 query and 3 KV heads. RoPE and tied embeddings. Begin with 512-token chunks. | [269 MB](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/model.safetensors), roughly 514 MiB FP32. Test causal loss, prefill and cached decode separately. |
| 3 • [ViT-B/16](https://huggingface.co/google/vit-base-patch16-224/tree/main) • [ViTForImageClassification](https://huggingface.co/google/vit-base-patch16-224/blob/main/config.json) | 12 blocks, 768 hidden, 3,072 FFN, 12 heads. 224-pixel inputs, 196 patches plus class token. Preserve trained head. | [346 MB](https://huggingface.co/google/vit-base-patch16-224/blob/main/model.safetensors), roughly 86M weights. Benchmark top-1 and top-5 only with properly licensed, mapped labels. |

### Candidate revision register

- MiniLM • `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- SmolLM2 • `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`
- ViT • `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3`

Plan a CPU-first pilot on 8 GiB with batch one, chunked inputs, one layer’s statistics and one export at a time. Prefer 16 GiB for repeated runs. These are engineering targets, not measured minimums. Use an optional GPU only after its driver and runtime review. Tied storage and buffer alignment affect actual memory.

### Why these three first

All admit the same narrowing of a hidden feed-forward expansion. At 50% uniform FFN removal MiniLM saves $6(2\cdot384+1)768=3{,}543{,}552$ parameters including the first bias. SmolLM2 saves $30\cdot3\cdot576\cdot768=39{,}813{,}120$ in its bias-free gated MLPs. Neither saving equals a 50% whole-model reduction.

[ResNet-18](https://huggingface.co/microsoft/resnet-18/tree/main) is the small CNN follow-up, with an Apache-2.0 card and [46.8 MB weights](https://huggingface.co/microsoft/resnet-18/blob/main/model.safetensors). A narrowed internal basic block is awkward for its stock configuration. The smaller [DeiT-tiny tree](https://huggingface.co/facebook/deit-tiny-patch16-224/tree/main) inspected lacked a default-branch Safetensors file, so it is excluded under this policy.

### Advertised weight SHA-256 values in the same order

These are registry metadata, not measurements of local files. The reviewed acquisition manifest must also cover every non-weight file.

```text
53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db
80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1
1cea07110a4a47edc51420b2dda6f3b8b58e7256e8f44b4ea6aa9696162ccb5d
```

## Make the compressed model executable

The calibration site is the input to the linear consumer **after** activation, gating or head concatenation. Preserve the consumer output width. A trained producer slice must actually disappear for a structured speed claim. Start with one common kept count across blocks governed by a scalar config field, allowing distinct kept indices per block.

| Operation | Tensor edits | Required invariants |
|---|---|---|
| [BERT](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/bert/modeling_bert.py) or [ViT](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/vit/modeling_vit.py) FFN | Keep selected rows of first linear and its bias. Keep and jointly refit matching columns of second. Preserve its bias. | Update `intermediate_size`. Preserve residual, norm, positions, embeddings, pooling and classifier. |
| [Llama](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/llama/modeling_llama.py) gated MLP | Keep identical rows of gate and up, including any biases. Fit down-projection columns from the gated product. | Set intermediate width. Leave RMSNorm, residual, token IDs, RoPE and tied LM head intact. |
| Multi-head attention | Remove complete aligned Q, K, V head rows and biases. Refit corresponding input columns of output projection on concatenated head activations. | Preserve original head dimension, scaling, softmax, positional encoding and output width. Merely changing head count can recompute head size. |
| Grouped-query attention | Delete a KV head together with its attached query heads. With 9/3 keep 6/2 or 3/1. Query-only deletion requires equal survivors per KV group. | Preserve head dimension 64 explicitly, RoPE pairs and query-to-KV mapping. Update both counts and caches. Test incremental generation against full sequence. |
| [ResNet](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/resnet/modeling_resnet.py) basic block | Slice first filter outputs, bias and matching BN affine terms and running buffers. Fit second convolution on unfolded patches grouped by input channel across kernel positions. | Keep skip and output intact. Respect grouped/depthwise divisibility. A per-offset moment omits cross-site terms. |
| Residual hidden width | Requires one compatible basis or index set across all branches, embeddings, norms, projections and readouts. | Defer. LayerNorm statistics and RMS scaling change. Absolute positions and tied embeddings must transform together. |

### Export contract

Instantiate a clean stock model from a minimal updated config. Copy allowed tensors, re-establish required aliases, verify the expected key and shape set, save safely, then load in a fresh offline process without GLP. Compare outputs and caches to the in-memory reduced model. Reject missing or silently initialized parameters except explicitly specified tied aliases or unused heads. Verify every element count and the actual executed matrix dimensions.

For one heterogeneous layer probe, report in-memory results only, or use a separately declared local architecture plus explicit manifest. If the stock loader cannot express the compressed shape, stop standard export for that operation. Never ship pickle or remote modeling code to work around a reload failure.

For uniform widths, choose global budgets against measured execution profiles on the deployment hardware. Later, only for configurations that can reload, search discrete per-layer options with a knapsack or Pareto frontier using measured incremental costs and validation loss. Rebenchmark shortlisted complete networks. Fused-kernel timing, memory peaks and interactions need not add across layers.

---

[Previous · Architecture and proposed API](08-architecture.md) · [Plan index](README.md) · [Next · Experimental design and numerical safeguards](10-experiments.md)
