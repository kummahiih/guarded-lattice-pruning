# Threat model and model security

[GLP design plans](README.md) · Phase 0 · 1 January 2027

## Establish trust before installing anything

**Initial assessment.** High consequence risks are code execution from packaging or model metadata, release substitution, hostile archive or tensor sizes, and exposure of calibration data. A successful attack can run under a developer account, poison results or reach a publication token. Treat a scanner, CI action and model repository as equally untrusted until their own review is complete.

| Boundary | Credible failure | First controls |
|---|---|---|
| Registry to reviewer | Look-alike package, taken-over account, altered wheel or build backend | Exact identity and owner, signed provenance, independent digest review, isolated non-executing inspection |
| Scanner to inventory | Parser exhaustion, active package resolution, advisory tampering or omitted packages | Normalize trusted lock data, cap resources, verify database identity and freshness, require count reconciliation |
| Hub to runtime | Pickle, custom operator, remote generation script, malicious tokenizer, shape bomb | Manifest-only staged acquisition, reviewed built-in classes, restricted filesystem, offline process |
| Data to experiment | Privacy leak through activation caches, poisoned calibration or test contamination | Local-only access, minimization, access controls, protected and expiring caches, source and split manifests |
| PR to release | Workflow injection, malicious cache reuse, writable credentials | Isolated runners and stores, protected release branch and environment, short-lived publication identity |
| Numerical output to user | Misreported safety, wrong masks, unusable exports | Objective binding, reproducible loss checks, clean reload, fail closed and publish raw comparisons |

### Findings with immediate design consequences

- [PyTorch GHSA-63cw-57p8-fm3p](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p) describes code execution despite `weights_only` through 2.9.1, patched in 2.10.0. [NumPy’s historical deserialization advisory](https://github.com/advisories/GHSA-9fq2-x9r6-wfmf) reinforces the ban on object arrays and pickle.
- [Transformers CVE-2026-4372](https://github.com/advisories/GHSA-29pf-2h5f-8g72) concerns a pre-5.3.0 trust bypass. [CVE-2026-9856](https://osv.dev/vulnerability/PYSEC-2026-3929) affects template-related export paths before 5.10.0. [CVE-2026-80047](https://github.com/advisories/GHSA-x9r9-c232-4q39) concerns custom generation downloads. Restrict both reading and writing and deny egress.
- [pip CVE-2026-13346](https://osv.dev/vulnerability/PYSEC-2026-3721) affected binary-only handling before 26.2. Use a reviewed installer against a closed wheelhouse. [MAL-2026-12503](https://osv.dev/vulnerability/MAL-2026-12503) is a malicious near-name, `numpyp`. This is distinct from NumPy and would evade a CVE-only policy.

These are selected records informing controls. They do not establish that the newer candidates have no vulnerabilities. No executable artifact was trusted, extracted, installed or scanned in this review.

### No silent suppressions

Block malicious, known-exploited, critical, reachable high and untriaged high findings, provenance mismatches and unsupported builds. Record every other finding with owner, scope, evidence and fix deadline. Require a second reviewer for a false-positive decision, including version, platform and reproducer or vendor evidence. Exceptions for lower residual risk require compensating controls, an expiry of at most 30 days and automatic reopening on change or expiry. Retain raw scanner reports alongside review decisions. Revoke compromised credentials and quarantine affected releases immediately.

## Hugging Face model admission policy

- Resolve full commit, license, allowed paths, exact lengths and SHA-256 values via reviewed metadata. Authenticate the manifest separately. One downloader may use scoped read credentials without passing tokens into redirects or the worker. Pilot limits per model are 512 MiB total, 64 files, 16 MiB per metadata file and 8 MiB per tensor header. Abort on actual streamed bytes too. Increases require recorded review.
- Admit [Safetensors](https://huggingface.co/docs/safetensors/index) only. Reject pickle, framework binaries, scripts, model-defined libraries, chat templates, custom generation, `auto_map`, adapters and custom operators. Bound JSON nesting, tokenizer vocabulary and input length. Validate index paths, unique keys, dtype, nonnegative shapes, checked products, exact offsets and total storage against a known architecture **before allocation**. Check finite weights and ties after loading.
- Instantiate allowlisted local classes from sanitized fields. Require `trust_remote_code=False`, `local_files_only=True` and safe tensor loading wherever supported. Before import set `HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, `HF_HUB_DISABLE_TELEMETRY=1` and [USE_HUB_KERNELS=0](https://huggingface.co/docs/transformers/main/en/kernel_doc/loading_kernels). Use built-in eager operators, fresh cache, OS network denial, read-only artifacts, quotas and no credentials. Enforce the same rules for tokenizers, processors, local datasets and reload. Disallow dataset scripts and cap decoded image size.
- Write a clean configuration and verified auxiliary files to a new directory. Never round-trip arbitrary paths or template names. Revalidate output hashes in a separate worker. Log only non-sensitive provenance. No automatic uploads.

---

[Previous · Experimental design and numerical safeguards](10-experiments.md) · [Plan index](README.md) · [Next · Dependency assessment](12-dependencies.md)
