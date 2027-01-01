# Scanner review and artifact admission

[GLP design plans](README.md) · Phase 0 · 1 January 2027

## Review the scanner before trusting its result

### Candidate A • OSV-Scanner under review

[Google OSV-Scanner v2.8.1](https://github.com/google/osv-scanner/releases/tag/v2.8.1), Apache-2.0, was released December 22. Its [Go manifest](https://github.com/google/osv-scanner/blob/v2.8.1/go.mod) declares 28 direct and 192 indirect requirements including build or test scope. A single executable is convenient for offline lock and SBOM scanning. The [offline mode](https://google.github.io/osv-scanner/usage/offline-mode/) loses call analysis and commit matching. Its [project security page](https://github.com/google/osv-scanner/security) alone cannot establish closure safety.

**Hold this build.** The [release job log](https://github.com/google/osv-scanner/actions/runs/50985659403/job/157403953646) shows Go 1.27.3. [GO-2026-7038](https://pkg.go.dev/vuln/GO-2026-7038) covers disproportionate JSON decoding resource use on Go 1.27 before 1.27.5. This is reason to investigate the embedded runtime and reachability. It does not show exploitation of the asset. Prefer a patched upstream build with verified build information.

[Release metadata](https://api.github.com/repos/google/osv-scanner/releases/tags/v2.8.1) advertised these SHA-256 values, recorded as review evidence only.

- Linux amd64 executable, 62,931,104 bytes
- `57f5f728d1d2e5fe74c38e9e900d3ce707316b206360cfc3a798eb997d183b1f`
- `multiple.intoto.jsonl` provenance bundle
- `4f86d1fed55744f333a2486e2a2589a8ac7c42a01db225e788ee160bc2d1a2f9`

### Candidate B • pip-audit in its own environment

[PyPA pip-audit 2.10.1](https://pypi.org/project/pip-audit/2.10.1/), Apache-2.0, June 10. Its [manifest](https://github.com/pypa/pip-audit/blob/v2.10.1/pyproject.toml) names CacheControl, cyclonedx-python-lib, packaging, pip-api, pip-requirements-parser, requests, Rich, tomli, tomli-w and platformdirs. Review the resolved graph outside the target environment. A [reported dependency issue](https://github.com/pypa/pip-audit/issues/1018) involved Rich pulling Pygments 2.19.2, with [a fix in 2.20.0](https://github.com/advisories/GHSA-5239-wwwm-4pmq). The scanner’s [own page](https://github.com/pypa/pip-audit/security) is only one channel.

PyPI lists `pip_audit-2.10.1-py3-none-any.whl`, publisher workflow [release.yml](https://github.com/pypa/pip-audit/blob/8894eb8cee033531a1fbd9f2fb160892531c14e3/.github/workflows/release.yml), and SHA-256

`99ef3f600a317c1945f1e89e227ef26e1c2d618429b8bd3fa6f4f7c440c4611a`

If approved, use only a complete normalized name/version inventory with `--disable-pip --no-deps --strict`. Reject URLs, local paths and executable directives before invoking it. Its online advisory lookups may disclose package names. Use a controlled mirror or approved non-sensitive inventory. No scanner has been selected for execution.

### Decision before the first lock

Start with manual checks of the [Go database](https://pkg.go.dev/vuln/), [PyPA advisories](https://github.com/pypa/advisory-database), vendor security pages and GHSA from a trusted review machine. Prefer a patched, attested offline OSV binary if the native inventory can be reconciled. A pinned pip-audit environment is a possible Python-specific secondary check. Do not add a third scanner until it resolves a measured coverage gap. Falling back to a live package resolver would invalidate this review.

For each candidate record the exact program, interpreter or embedded runtime, transitive versions, source dependencies absent from the shipped executable, verifier, database engine, image and execution privileges. Compare release-time and current advisories independently. An empty project advisory page is weak negative evidence. Never pass an unreviewed PR workspace or manifest directly to either tool.

## Bootstrap and artifact admission

### Minimum chain of trust

1. **Declare roots.** Start with a maintained, signed OS image, its package verification keys, a reviewed interpreter and hashing and signature tools already governed by that image. Record image digest, time source, CA roots and trust identities. An independently supplied second machine or reviewer checks changes. A scanner cannot bootstrap its own verifier.
2. **Inspect before resolving.** Use registry metadata and tagged manifests to build separate runtime, integration, test, build, scanner, action and GPU inventories. Obtain independent [PyPA advisory records](https://github.com/pypa/advisory-database), [OSV](https://osv.dev/), [GitHub advisories](https://github.com/advisories), [Go database](https://vuln.go.dev/), vendor and distro records. Sources overlap. Log snapshot digests, timestamps, aliases, yanks and missing coverage. Include malware lists and non-CVE notices.
3. **Authenticate in quarantine.** After design approval, retrieve only allowlisted bytes into a disposable, unprivileged workspace. Bind [OSV provenance](https://google.github.io/osv-scanner/installation/) to expected repository, tag, build workflow and subject digest. Check [PyPI attestations](https://docs.pypi.org/attestations/) against the expected identity. Verify the verifier and trust bundle by the same process, or use the OS trust root. Same-site digests detect corruption but do not independently authenticate a compromised publisher.
4. **Inspect without executing.** Bound archive bytes, expansion, entry count and nesting. Reject traversal, absolute paths, duplicate names, links, device files and ambiguous encodings. Examine wheel RECORD and METADATA, entry points, `.pth`, startup hooks, scripts, obfuscation, subprocess or network behavior, permissions, unexpected binaries, RPATH and vendored components. Inspect Go build metadata and native imports without loading libraries. Check source diffs against the prior reviewed release.
5. **Lock and test.** Pin the accepted version, platform tags, every artifact hash, source commit, signer, interpreter, native libraries and advisory snapshot. Verify wheel-only, hash-enforced, no-index installs with all dependencies explicit and no resolver fetching. Reject missing wheels. Run positive and negative advisory fixtures in an offline sandbox. Reconcile package counts and independently verify scanner closure before trusting any output.

### Build and native scope

Candidate [pip 26.3.1](https://pypi.org/project/pip/26.3.1/) and [build 1.6.1](https://pypi.org/project/build/1.6.1/) are MIT, released Dec 10 and Sep 10 respectively. Review [pip](https://github.com/pypa/pip) vendoring and [build](https://github.com/pypa/build) hooks, packaging and pyproject-hooks. [flit_core 4.2.0](https://github.com/pypa/flit/blob/4.2.0/flit_core/pyproject.toml), BSD-3, Oct 27, declares no external dependencies. Inspect vendored TOML code. Keep package metadata static. Build backends still execute. Do not mix the scanner’s build constraints with GLP’s.

No dev or test packages initially beyond the standard library and tested profiles. For GPU support inventory driver, CUDA runtime, cuBLAS, cuSOLVER, cuDNN, NCCL and Triton where present. Check [NVIDIA bulletins](https://nvidia.custhelp.com/app/answers/detail/a_id/5755) and [OS driver advisories](https://ubuntu.com/security/CVE-2025-33221). Keep GPU access out of untrusted jobs. Static review and negative scans cannot prove absence of malware.

Revisit [secure installation guidance](https://pip.pypa.io/en/stable/topics/secure-installs/) for each supported installer. Close the lock over environment markers and extras for each ABI. Do not combine CPU and GPU indexes through unprioritized fallback. Treat a scanner update, changed wheel, runner image or mutable action subdependency as a new artifact review. Refresh feeds before each release and fail the release gate if the latest verified advisory snapshot is more than 24 hours old.

---

[Previous · Dependency assessment](12-dependencies.md) · [Plan index](README.md) · [Next · CI, release security and disclosure](14-ci-and-release.md)
