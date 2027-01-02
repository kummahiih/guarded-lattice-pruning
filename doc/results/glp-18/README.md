# GLP-18 · CPU numerical environment

**2 January 2027 · Hold.** GLP-19 cannot use this worker. The installed files differ from their inventories, the original wheels and image lack authenticated build evidence, and neither scanner has an independently reviewed verification chain. No exception was granted. No software was installed, no scanner was selected or run and no numerical package was imported.

The candidate is CPython plus one NumPy wheel. It provides FP64 matrix products and [LAPACK solves](https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html) without SciPy, a model framework or a GPU. This assessment follows the [dependency plan](../../12-dependencies.md) and [bootstrap policy](../../13-scanner-bootstrap.md). It covers the installed 2.3.5 distribution. The plan's [2.6.0](https://pypi.org/project/numpy/2.6.0/) and [pip 26.3.1](https://pip.pypa.io/en/stable/news/) would need their own review.

## What was measured

[profile.json](profile.json) inventories 11 candidate artifacts. Nine entries carry local file SHA-256 values. The two `published_sha256` fields describe registry wheels whose original bytes were unavailable. None of the 11 has complete verified coverage. Unknowns are omitted. The nine open findings are manual observations, with no scanner report or verified feed snapshot.

The host reported Debian 13.7, Linux 6.18.64 x86-64, CPython 3.12.16 built 8 December 2026 with Clang 23.1.3, SOABI `cpython-312-x86_64-linux-gnu`. The interpreter, libc, ensurepip, NumPy metadata and three bundled library hashes matched the [GPU-02 measurements](../gpu-02/README.md). That review also covers the loader, OpenSSL and Expat leads. Image identity, patches and the full interpreter closure remain unverified. The ambient site has 130 distribution directories and a `distutils-precedence.pth` startup hook. Keep it outside the proposed isolated profile.

With `python3 -B -S`, read the installed `RECORD` files as CSV. For each hashed row, compare the recorded byte length and URL-safe base64 SHA-256 with the file. Count missing files separately. The unhashed rows are bytecode paths and the records themselves.

| Installed distribution | Rows | Match | Missing hashed file | Hash or size mismatch | Unhashed |
|---|---:|---:|---:|---:|---:|
| NumPy 2.3.5 | 1,313 | 414 | 489 | 0 | 410 |
| pip 26.3 | 960 | 509 | 0 | 9 | 442 |

- All 489 missing NumPy entries were under `tests/`. The nine pip differences comprise three launchers and six vendored distlib Windows executables. Image trimming or repackaging could explain differences. Require a signed change manifest or a clean replacement.
- Installed pip's `direct_url.json` quotes the PyPI digest. The same-named ensurepip wheel differs. Bounded ZIP inspection in memory found 513 unique entries. Of the 441 `pip/` Python sources, one differed from the installed tree. The bundled `_internal/cli/index_command.py` uses the standard SSL default context in place of the vendored truststore context. Verify the patch, roots and intended certificate policy independently.
- NumPy metadata requires Python ≥3.11 and lists no `Requires-Dist`. Entry points include `f2py`, `numpy-config`, array API, pkg-config and PyInstaller hooks. Static `readelf -d` inspection found 19 NumPy extensions. Three reference the bundled ILP64 OpenBLAS with RPATH `$ORIGIN/../../numpy.libs`. OpenBLAS and libgfortran use `$ORIGIN`. The [inventory](profile.json) follows the native references through libquadmath, zlib, libgcc, libstdc++ and glibc. The glibc family includes the loader, libm, pthread, dl and util. Confirm actual loader resolution and signed package revisions. Shared-object suffixes alone cannot identify source builds.

| Additional local file | SHA-256 |
|---|---|
| NumPy RECORD | `6b617ed2ee8397bdd738aa4e7d9985308d9481f21e372c0cfb657679a3288a9c` |
| pip RECORD | `131290b083059128d0832839144c9bc6c9e5ca904d4890ce080da462b8685eee` |
| pip `_vendor/vendor.txt` | `11885a895536bbc3dbf956f493d775fab0ba0bcde182b8d2549f2cbd2ed9fd76` |
| NumPy `_multiarray_umath` | `ba96467ae494babaf7c3458b09cc03c4200c2e10010860d80e452ffb8b01c8cd` |
| NumPy `_umath_linalg` | `64bfb8bb8a1a09ca31f7a6e307a87b4c78a75f3489aaf3c61ed8aa4ffada9845` |
| NumPy `lapack_lite` | `93ca06e05991d23cc5fa02e76c757b97cf20b5ef29ec0ef69fb88a2432ddf5d5` |
| libm.so.6 | `6d567d53e895273ca14a1f9dc164fc6c8d39aed2f60aa46a733c2784228915f3` |

## Provenance and advisories checked on 2 January 2027

**Interpreter.** [CPython 3.12.16](https://www.python.org/downloads/release/python-31216/) is a 25 October 2026 source-only security release addressing CVE-2026-115557. [The tag](https://github.com/python/cpython/commit/2c2462afc5d978d31f3d073001fc202d269917ff) and XZ SHA-256 `b5796915dc45ff745cfb4e990a7e7c93d6f546328a102ce31448d69ebc37575c` identify reference source. Its published signatures and SPDX file still need verification and linkage to this executable.

**Installer.** [pip 26.3](https://pypi.org/project/pip/26.3/) was published on 2 November 2026 from [release.yml](https://github.com/pypa/pip/blob/191854fba83d1c69534f974564af85632372d995/.github/workflows/release.yml). [PYSEC-2026-3721](https://osv.dev/vulnerability/PYSEC-2026-3721) (29 July, updated 10 September 2026) also uses CVE-2026-13346 and GHSA-qwm4-qh6w-59xr. The index handling fix landed in 26.2. The installed vendor list has 18 pins including requests 2.34.2, urllib3 2.8.0, Pygments 2.21.0 and truststore 0.10.5. Review the actual vendored subsets, licenses and patches before admission.

**Backend.** [NumPy 2.3.5](https://pypi.org/project/numpy/2.3.5/) was released on 16 November 2025. The local `version.py` revision matches [the tag target](https://github.com/numpy/numpy/commit/c3d60fc8393f3ca3306b8ce8b6453d43737e3d90). [GitHub](https://github.com/numpy/numpy/releases/tag/v2.3.5) reports a signed tag with key ID `679F228377C5247B`. PyPI identifies a [separate publishing workflow](https://github.com/numpy/numpy-release/blob/6003b1fd946d18026b4811d97478e02c70208c52/.github/workflows/wheels.yml) for the exact cp312 dual-tag Linux wheel. Verify this chain against the bytes. Local license notices include BSD-3-Clause, MIT and Zlib plus the native terms in the inventory.

- For disputed CVE-2019-6446, [PYSEC-2019-108](https://osv.dev/vulnerability/PYSEC-2019-108) (updated 10 June 2026) lists 1.16.1 as fixed. [GHSA-9fq2-x9r6-wfmf](https://github.com/advisories/GHSA-9fq2-x9r6-wfmf) (updated 6 July 2026) lists 1.16.3. Preserve both ranges for this one issue. 2.3.5 is outside both. Exclude object arrays and pickle. The [21 July malware notice](https://github.com/advisories/GHSA-qj64-28j2-ph8g) for `nhmpy` concerns a distinct package.
- Local build metadata reports GCC 14.2.1, Cython 3.2.1 and dynamic-architecture OpenBLAS 0.3.30 with 64-bit integers. Compare [upstream source](https://github.com/OpenMathLib/OpenBLAS/commit/993fad6aebbce34a97d3f8c34d6d79d35b64cc48) with NumPy's [patched scipy-openblas 0.3.30.7](https://github.com/numpy/numpy/pull/30157). The [15 January 2026 changelog](https://github.com/OpenMathLib/OpenBLAS/blob/develop/Changelog.txt) reports a 0.3.31 reversion for a possible 0.3.30 matrix multiplication race and incorrect results. Establish the shipped patch set, thread limits and CPU dispatch before relying on FP64 results.
- The [Debian tracker](https://security-tracker.debian.org/tracker/source-package/glibc) lists four open trixie issues recorded in the JSON, including [CVE-2026-148716](https://security-tracker.debian.org/tracker/CVE-2026-148716) against the observed libc build. For [CVE-2026-85091](https://security-tracker.debian.org/tracker/CVE-2026-85091), Debian lists a fixed zlib package ending in `deb13u1`. The worker's file name lacks that patch information. Verify distributor records and triage reachability for each issue.

## Scanner and verifier review

Both scanner candidates remain on hold. The published hashes below and in the [bootstrap review](../../13-scanner-bootstrap.md) identify comparison targets only. These tools are Apache-2.0 projects. Neither executable nor verifier was acquired for static inspection. Signatures, embedded dependencies, provenance subjects, privileges and runtime behavior remain unverified.

- **OSV-Scanner 2.8.1.** The [22 December 2026 release](https://github.com/google/osv-scanner/releases/tag/v2.8.1) and [asset metadata](https://api.github.com/repos/google/osv-scanner/releases/492332762) agree with the recorded Linux amd64 executable and `multiple.intoto.jsonl` digests. The [manifest](https://github.com/google/osv-scanner/blob/1ee9155198d8701459969e99cf07c9520a7f2111/go.mod) has 28 direct and 192 indirect requirements including build and test dependencies. Check the actual binary for Go 1.27.3, osv-scalibr, SQLite and bbolt. [GO-2026-7038](https://pkg.go.dev/vuln/GO-2026-7038) (CVE-2026-97050, 8 December, revised 11 December) covers JSON resource use before 1.27.5 on that branch. Require a verified patched build. [Offline operation](https://google.github.io/osv-scanner/usage/offline-mode/) limits analysis.
- **SLSA verification.** The [scanner guide](https://google.github.io/osv-scanner/installation/) points to [slsa-verifier](https://github.com/slsa-framework/slsa-verifier), archived 2 December 2026. Its [2.7.1 manifest](https://github.com/slsa-framework/slsa-verifier/blob/ea584f4502babc6f60d9bc799dbbb13c1caa9ee6/go.mod) has 20 direct and 86 indirect requirements. sigstore-go 0.6.2 warrants review against [CVE-2026-54787](https://github.com/advisories/GHSA-wqqc-jjcq-vfxm) (9 June 2026, fixed in 1.2.1). The notice concerns self-managed long-lived keys without certificates. Applicability to this workflow is unestablished. Review the [successor](https://github.com/slsa-framework/verifier) independently before use.
- **pip-audit 2.10.1.** [PyPI](https://pypi.org/project/pip-audit/2.10.1/) confirms the bootstrap wheel digest and 10 June 2026 publisher. The [manifest](https://github.com/pypa/pip-audit/blob/8894eb8cee033531a1fbd9f2fb160892531c14e3/pyproject.toml) has ten runtime requirements. Check Rich's actual [Pygments dependency](https://github.com/pypa/pip-audit/issues/1018) against [CVE-2026-4539](https://github.com/advisories/GHSA-5239-wwwm-4pmq) (22 March 2026, fixed in 2.20.0). Python coverage alone misses native components. Avoid live resolution and disclosure of inventory.
- **PyPI verification.** [pypi-attestations 0.0.32](https://pypi.org/project/pypi-attestations/0.0.32/) (23 November 2026) lists wheel SHA-256 `ec7bc5919783964a2b4605fc10e2167a2031daa1efbc04bfadc4a653cda480e6`. The [seven dependencies](https://github.com/pypi/pypi-attestations/blob/7951517b72588dd75973cf33d526bb0c620a81bd/pyproject.toml) include Sigstore and cryptography. Verify that closure, native code, trust bundle and transparency evidence through an independent root.

## Conditions to lift the hold

1. Obtain a signed isolated image manifest, trusted keys, clock, CA roots and separately reviewed verification tools. Confirm interpreter and installer builds. Resolve the file discrepancies above or replace the affected artifacts with authenticated builds.
2. With applicable approval, inspect exact allowlisted bytes in quarantine. Verify each signer, repository, tag, workflow, digest and source-to-build link. Reconcile archive contents, startup hooks, native linkage, licenses and scanner build metadata with complete, separate runtime and tooling inventories.
3. Authenticate current advisory snapshots, reconcile aliases, yanks, malware, vendor fixes and all counts. Resolve blocking findings under the [threat policy](../../11-threat-model.md). Require a second review and offline positive and negative controls for the reviewed scanner. Refresh verified feeds within 24 hours of any release.
4. Record the reviewed decision and validity window for that exact profile. Obtain separate installation and execution approval as applicable. Use an isolated, hash-locked, offline wheelhouse without dependency resolution. Verify the resulting installation before GLP-19.

## Replay the local decision

The [checker](../../../src/guarded_lattice_pruning/profile_review.py) compares supplied evidence. It cannot discover omitted edges, authenticate receipts or grant execution permission. The [test miniature](../../../tests/test_profile_review.py) uses invented receipts. A complete inventory counts unique artifacts, including separately isolated scanner and verifier dependencies. `checked_count` counts artifacts with completed coverage. `finding_count` counts raw residual reports. `issue_count` groups linked aliases per artifact. Every row must independently satisfy the short-lived exception policy. Manual web checks do not populate the verified snapshots.

```sh
PYTHONPATH=src python3 -B -S - <<'PY'
from datetime import date
import json
from pathlib import Path
from guarded_lattice_pruning.profile_review import check_profile

record = json.loads(Path("doc/results/glp-18/profile.json").read_text(encoding="utf-8"))
review = check_profile(record, as_of=date(2027, 1, 2))
print("hold" if review.holds else "consistent", len(review.issues), "issues")
print(*review.issues, sep="\n")
print(*record["holds"], sep="\n")
PY
```
