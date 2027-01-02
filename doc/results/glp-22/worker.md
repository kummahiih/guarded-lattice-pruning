# CPU worker inventory · 2 January 2027

**The selected Python environment lacks the model stack.** Its 130 top-level distribution records and module names include none of torch, Transformers, Tokenizers, Safetensors, huggingface-hub, hf-xet or kernels. Other gaps against the [candidate manifests](../../12-dependencies.md) include filelock, NetworkX, Jinja2, fsspec, regex, Typer, tqdm and httpx2. The installed httpx 0.28.1 and httpcore 1.0.9 are different distributions from httpx2 and httpcore2.

## Local measurements

The host reported Debian 13.7, Linux 6.18.64 x86-64 and CPython 3.12.16 with ABI `cpython-312-x86_64-linux-gnu`. With `python3 -B -S`, inspected the interpreter's site directory as files. No third-party imports, installations, scanners or model access were needed. The review covers this interpreter only.

All nine file hashes in the [GLP-18 inventory](../glp-18/profile.json) matched, including Python, ensurepip, glibc and the three NumPy math libraries. The [GPU-02](../gpu-02/README.md) hashes for the ELF loader, Python SSL and Expat extensions and the METADATA files of NumPy, setuptools, SymPy, mpmath and typing-extensions also matched.

For the distributions below, compared each hashed `RECORD` row's byte count and URL-safe base64 SHA-256 with the installed file. Excluded paths resolving outside the interpreter prefix. Local agreement cannot authenticate the original wheel or establish compatibility with a future lock.

| Installed distribution | Rows | Match | Unhashed | Other |
|---|---:|---:|---:|---|
| NumPy 2.3.5 | 1,313 | 414 | 410 | 489 missing |
| pip 26.3 | 960 | 509 | 442 | 9 mismatches |
| setuptools 84.2.1 | 579 | 349 | 230 | — |
| typing-extensions 4.16.0 | 7 | 5 | 2 | — |
| SymPy 1.14.0 | 3,106 | 1,572 | 1,534 | — |
| mpmath 1.3.0 | 181 | 93 | 88 | — |
| PyYAML 6.0.3 | 44 | 25 | 19 | — |
| packaging 26.4 | 52 | 29 | 23 | — |
| Click 8.4.2 | 41 | 23 | 18 | — |
| certifi 2026.10.19 | 19 | 12 | 6 | 1 external link |

## Static findings

- NumPy and pip reproduce the [earlier discrepancies](../glp-18/README.md). Their RECORD file hashes also match the earlier assessment. Signed distribution changes or clean replacements remain necessary.
- The setuptools RECORD includes `distutils-precedence.pth` (SHA-256 `2638ce9e2500e572a5e0de7faed6661eb569d1b696fcba07b0dd223da5f5d224`). Its startup code can install the distutils shim. The vendored tree contains 12 nested distribution records, including packaging 26.3 alongside the ambient 26.4. Review the hook and vendored copies separately.
- PyYAML declares MIT and includes `_yaml.cpython-312-x86_64-linux-gnu.so` (SHA-256 `957a099a4521c1f7669306fb6f79ca63fa4b9a0b4c463f7cac833a65a5c5c0cb`). Reading the ELF dynamic section found `libpthread.so.0` and `libc.so.6` as direct dependencies and no RPATH or RUNPATH. The file contains LibYAML symbol names. Verify any embedded parser revision, build and license separately. The observed `libpthread.so.0` hash was `85e21f7dba0394411d00959176fd18b470e575b0b05f1f4f41e5636802ce0500`. Static references cannot establish runtime resolution.
- The certifi `cacert.pem` path resolves to the operating system CA bundle outside the prefix. Its bytes were excluded. Verify trust roots separately and deny network access during execution, even if a transitive package includes HTTP or Hub clients.
