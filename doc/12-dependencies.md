# Dependency assessment

[GLP design plans](README.md) · Phase 0 · 1 January 2027

The [threat model](11-threat-model.md) and [scanner bootstrap plan](13-scanner-bootstrap.md) govern any future dependency selection.

These are **observed releases for review**, with source and registry links. No platform combination is approved. Begin with a CPU-only Linux x86-64 reference profile. Choose a supported CPython patch after checking all wheels, including the optional stack. Keep the public support range distinct from hash-locked experiment profiles.

| Component | Rationale, provenance and activity | Native, build and transitive review |
|---|---|---|
| [CPython](https://www.python.org/downloads/) 3.14.11 • [PSF](https://github.com/python/cpython) | Dec 8, 2026. Runtime and `unittest`, fractions, JSON, clocks and hashes. | Verify interpreter and OS provenance, OpenSSL, expat, compression libraries and bundled pip. Disable user site and inherited paths. |
| [NumPy 2.6.0](https://pypi.org/project/numpy/2.6.0/) • [BSD-3](https://github.com/numpy/numpy) | Dec 28. Only mandatory external numerical package. Requires Python 3.12+. | No routine Python runtime dependency tree. Release also lists 0BSD, MIT and CC0. Review bundled BLAS, compiler runtimes, native loaders, CPU dispatch and licenses. Avoid Meson source builds. |
| [torch 2.16.0](https://pypi.org/project/torch/2.16.0/) • [mixed licenses](https://github.com/pytorch/pytorch) | Dec 17. Optional model execution, GPU backend and triangular solves. | [Manifest](https://github.com/pytorch/pytorch/blob/v2.16.0/tools/metadata/dependencies.py) includes filelock, typing-extensions, setuptools, SymPy, NetworkX, Jinja2 and fsspec. Review C++, OpenMP, GPU extras and Apache, LLVM exception, BSD, BSL, ISC, MIT and Zlib terms. |
| [transformers 5.27.1](https://pypi.org/project/transformers/5.27.1/) • [Apache-2.0](https://github.com/huggingface/transformers/blob/v5.27.1/setup.py) | Dec 11. Optional stock architectures, tokenizer and config handling. | Tagged setup includes Hub, NumPy, packaging, PyYAML, regex, Typer, Safetensors, tqdm, tokenizers 0.23.1–<0.24 and kernels 0.19.1–<0.20. Disable Hub kernels. |
| [safetensors 0.8.0](https://pypi.org/project/safetensors/0.8.0/) • [Apache-2.0](https://github.com/safetensors/safetensors/blob/v0.8.0/bindings/python/pyproject.toml) | Jun 9. Optional direct boundary for header inspection and tensor I/O. Stable files lacked PyPI provenance in this check. | Rust, PyO3 and maturin. Review Cargo closure and publisher transition. Require independent source-to-wheel evidence or hold. |
| [huggingface-hub 2.9.0](https://pypi.org/project/huggingface-hub/2.9.0/) • [Apache-2.0](https://github.com/huggingface/huggingface_hub/blob/v2.9.0/setup.py) | Dec 30. Transitive via Transformers. Only a separate acquisition process may use its network capabilities. | Click, filelock, fsspec, httpx2, packaging, YAML, tqdm, typing extensions and native hf-xet on common architectures. Review auth, cache paths, entry points and implicit networking. |

PyPI reported provenance for the listed NumPy, torch, Transformers and Hub release files. Verify statements against each exact artifact and expected publisher. The [Safetensors foundation transition](https://www.linuxfoundation.org/press/pytorch-foundation-announces-safetensors-as-newest-contributed-project-to-secure-ai-model-execution) warrants explicit continuity checks. Release dates indicate activity, not maintainer integrity. Full ownership histories were unavailable. Review changes in publisher identity, keys, maintainers, deleted releases and unusual cadence at every update.

## Direct-dependency rule

No inherent network access, elevated permissions or writes outside controlled paths are needed by the numerical core. Opt out of automatic dataset, progress, plugin, image or sentence-embedding stacks. Use preprocessed tensors where possible. Any additional image decoder must receive a separate parser and native-library review. Inspect [Hub](https://github.com/huggingface/huggingface_hub/security), [Safetensors](https://github.com/safetensors/safetensors/security), [PyTorch](https://github.com/pytorch/pytorch/security/policy), [Python](https://www.python.org/dev/security/), [NumPy](https://github.com/numpy/numpy/security) and [Transformers](https://github.com/huggingface/transformers/security) upstream notices alongside ecosystem records. No complete transitive audit or safe-to-install determination has been made.

---

[Previous · Threat model and model security](11-threat-model.md) · [Plan index](README.md) · [Next · Scanner review and artifact admission](13-scanner-bootstrap.md)
