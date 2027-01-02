# GPU-02 · Ubuntu desktop review

**Formal validation environment.** The maintainer designated this Ubuntu desktop as the GPU optimizer's CPU and CUDA validation environment and accepted the [GPU-09 results](../gpu-09/README.md) for merge. Use the repository's `env` interpreter with PyTorch `2.16.0+cu132` for both devices.

**2 January 2027 · Independent environment review.** The broader CPU and CUDA holds remain in place. The contributor's package versions match the planned environment. The reported driver meets the CUDA 13.2 Update 2 version requirement. The available evidence does not establish which exact artifacts were installed or which native libraries the process loads.

| Target | Evidence available | What remains open |
|---|---|---|
| Desktop CPU | Ubuntu 26.04.1 LTS, CPython 3.14.4, torch metadata 2.16.0, 30 other distributions and two matching offline checks | Interpreter patch status, installation receipts, bundled CPU math libraries and verified advisory coverage |
| Desktop CUDA | Same environment, reported RTX 4070 Ti, NVIDIA module 595.112.13, CUDA runtime package 13.2.86 | CPU checks above, signed driver and matching user libraries, exact CUDA dependency and loader checks |
| [Debian worker](README.md) | Rechecked the three recorded local hashes for Python, glibc and bundled pip. All matched. No torch installation in the checked site directories or visible NVIDIA device nodes | Existing worker holds remain independent of the desktop |

## What matched

The [calibration log](../gpu-03/README.md) reported Python 3.14.4, torch `2.16.0+cu132`, CUDA 13.2 and a GeForce RTX 4070 Ti. The [refit log](../gpu-04/README.md) recorded 14 focused and 27 full tests per device. Both logs predate the current inventory, which includes NumPy. They establish functional results for those revisions only.

The contributor supplied 31 distribution names and versions from installed metadata. After normalizing case and separators, all 29 entries from the CPython 3.14 Linux x86-64 wheel plan matched. The other two were [pip 26.3.1](https://pypi.org/project/pip/26.3.1/) and [NumPy 2.6.0](https://pypi.org/project/numpy/2.6.0/). The NumPy candidate digest is also in [requirements.txt](../../../requirements.txt). The separate staging report was unavailable and the staging directory yielded zero wheel files.

The [desktop record](desktop.json) separates the reported versions from the 31 candidate filenames and SHA-256 values checked against the linked PyPI release pages. The original 29 sorted `filename SHA256` lines joined with LF and no trailing newline hash to `1fb1c2618aff553a819a00633dd9cddae7c06322ffaa04561e5b27a77ce58ec4`. Candidate digests stay outside the fields used for installed artifact verification. A null license means the review could not establish a license expression from the registry page. Review all bundled notices and the applicable [CUDA](https://docs.nvidia.com/cuda/archive/13.2.2/eula/index.html) and [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html) terms before use or redistribution.

For the [torch CPython 3.14 wheel](https://pypi.org/project/torch/2.16.0/#files), PyPI identifies the [publishing workflow](https://github.com/pytorch/test-infra/blob/0d7f1347ad1d1cdf05dd569b8df193ec051778f7/.github/workflows/release-pypi.yml) and a 17 December 2026 attestation. The contributor read `torch/version.py` as text. It reports `2.16.0+cu132`, CUDA 13.2 and revision `3136e671`. This is the direct parent of [v2.16.0](https://github.com/pytorch/pytorch/releases/tag/v2.16.0). The [one intervening commit](https://github.com/pytorch/pytorch/compare/3136e671b6655d0fc6b0ac390914ce030fdb473c...27e20e8715c941909a0fabc8d9efb408936a04b1) changes two documentation files only. The installed binaries still need a verified link to the attested artifact.

## Ubuntu packages and startup

The contributor supplied eight installed amd64 package revisions and three matching i386 entries for libc6, libexpat1 and libnvidia-compute-595. The [desktop record](desktop.json) retains these eleven observations separately from the Python inventory. They identify installed package versions. The signed package indexes and installed file contents were unavailable for inspection.

| Reported amd64 components | Installed revision | Ubuntu 26.04 comparison |
|---|---|---|
| python3.14, python3.14-minimal, libpython3.14-stdlib | `3.14.4-1ubuntu0.2` | Python revision matches [USN-8744-1](https://ubuntu.com/security/notices/USN-8744-1) of 10 September 2026 |
| libssl3t64 | `3.5.5-1ubuntu3.8` | Matches [USN-9466-1](https://ubuntu.com/security/notices/USN-9466-1) of 3 December |
| libc6 | `2.43-2ubuntu2.9` | Matches [USN-9923-1](https://ubuntu.com/security/notices/USN-9923-1) of 23 December |
| libexpat1 | `2.7.4-1ubuntu0.6` | Matches [USN-9925-1](https://ubuntu.com/security/notices/USN-9925-1) of 24 December |
| nvidia-driver-595-open, libnvidia-compute-595 | `595.112.13-0ubuntu0.26.04.1` | Both upstream versions match the loaded module. The [Ubuntu archive](https://archive.ubuntu.com/ubuntu/pool/restricted/n/nvidia-graphics-drivers-595/) lists this driver build |

The virtual environment reports Python 3.14.4 and excludes system site packages. Its one reported [startup file](https://docs.python.org/3.14/library/site.html), `distutils-precedence.pth`, enables the local distutils shim by default. Its reported SHA-256 matches the 151-byte setuptools 84.2.1 RECORD entry and the [tagged template](https://github.com/pypa/setuptools/blob/v84.2.1/setup.py) with the final newline. The [shim module](https://github.com/pypa/setuptools/blob/v84.2.1/_distutils_hack/__init__.py) is checked separately by the offline tool. The record's two source digests are per-file expectations.

## Component checks

- **Driver.** The RTX 4070 Ti has [compute capability 8.9](https://developer.nvidia.com/cuda/gpus). The reported 595.112.13 exceeds [CUDA 13.2 Update 2's Linux reference of 595.71.05](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-toolkit-release-notes/index.html) and the [September GeForce R595 fix of 595.91.07](https://nvidia.custhelp.com/app/answers/detail/a_id/5861). The [December bulletin](https://nvidia.custhelp.com/app/answers/detail/a_id/5950), revised 9 December 2026, lists 595.112.13 for specific R595 product lines, without a separate GeForce row. [Ubuntu's CVE-2026-65152 entry](https://ubuntu.com/security/CVE-2026-65152) still lists the 26.04 R595 packages for evaluation. Confirm applicability and package provenance.
- **CUDA libraries.** The [torch 2.16 Linux cu132 build matrix](https://github.com/pytorch/pytorch/blob/v2.16.0/.github/scripts/generate_binary_build_matrix.py#L73-L82) pins toolkit 13.2.2, cuBLAS 13.4.3.11 and cuSOLVER 12.2.0.11. The reported versions agree, including the deliberate cuBLAS difference from the toolkit table's 13.4.1.3. The cuDNN, cuSPARSELt, NCCL, NVSHMEM and Python binding versions also satisfy those entries.
- **Linker.** The reported Linux torch metadata selects the `nvjitlink` extra of cuda-toolkit 13.2.2. That extra specifies `nvidia-nvjitlink>=13.2.86,<14`. The installed 13.5.79 satisfies this range. The reported cuFFT, cuSOLVER and cuSPARSE requirements add no version bounds. [NVIDIA's linker rules](https://docs.nvidia.com/cuda/nvjitlink/index.html#compatibility) still require checking input and linked-library versions. The [driver compatibility rules](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) also limit newer features and PTX compilation.
- **Interpreter and installer.** [CPython 3.14.11](https://www.python.org/downloads/release/python-31411/) superseded 3.14.4 on 8 December 2026. Ubuntu backports fixes. Its records for [CVE-2026-115557](https://ubuntu.com/security/CVE-2026-115557) and [CVE-2026-115791](https://ubuntu.com/security/CVE-2026-115791) still flag python3.14 on 26.04 for evaluation. The September notice alone cannot resolve those later findings. [USN-9852-1](https://ubuntu.com/security/notices/USN-9852-1) of 16 December concerns Ubuntu's pip packages. Review the virtual environment's pip wheel and its vendored code separately.
- **Advisories.** [GHSA-v32g-mr63-3j83](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83) of 10 November 2026 lists a patch in torch 2.15.0. This optimizer uses no checkpoint loading. The [scanner review](../../13-scanner-bootstrap.md) remains in force, including the [Go runtime finding](https://pkg.go.dev/vuln/GO-2026-7038). These manual checks leave the full dependency and advisory review open.

## Check the desktop files offline

From the repository root with the desktop environment at `env`, leave its files unchanged during the check. Run the system interpreter with site initialization disabled.

```sh
/usr/bin/python3 -I -B -S tools/verify_desktop.py
```

The [verification tool](../../../tools/verify_desktop.py) reads the 31 distribution names and versions, streams files listed with SHA-256 in local RECORDs, and compares the two setuptools samples against upstream source. It includes recorded scripts inside the environment and counts native files by their shared-library suffix. It reports untracked site files and excludes generated bytecode without hashes. It prints only counts. Any discrepancies or incomplete checks return a nonzero exit status. A clean result establishes consistency with local records, which could themselves have changed.

The contributor ran the check twice on the same installation at [`002081f`](https://github.com/kummahiih/guarded-lattice-pruning/commit/002081f9831a1db1cf4b8dee10e73acec51598c7). Both runs returned [identical counts](desktop.json). Each checked 20,375 files across 31 distributions, including 133 files with shared-library names. All eight discrepancy counts were zero. The startup file list and both setuptools samples matched. The check did not import PyTorch or determine which libraries the process loads.

## Evidence needed to change the decision

1. Reconcile the interpreter, installer, all 31 distributions and native dependencies with independently authenticated build records. Compare [installed files](https://packaging.python.org/en/latest/specifications/recording-installed-packages/) against verified artifacts, including files outside wheel records, executable startup hooks, BLAS, OpenMP and C++ runtimes. Local metadata alone cannot authenticate its own hashes.
2. Verify signed driver and user-space packages and inspect the native dependency paths for this GPU. Reconcile the actual versions with the reviewed CUDA combination. Keep hostnames, serial numbers and raw local paths out of Git.
3. Complete the [scanner and advisory checks](../../13-scanner-bootstrap.md#bootstrap-and-artifact-admission) with verified snapshots and independent review. Resolve findings, record provenance and a validity period, and reassess both targets. No exceptions were granted.

Replay the two independent records without importing an optional package.

```sh
PYTHONPATH=src python3 -B -S - <<'PY'
import json
from datetime import date
from pathlib import Path
from guarded_lattice_pruning.gpu_profile import check_profile

for name in ("profile", "desktop"):
    path = Path("doc/results/gpu-02") / (name + ".json")
    result = check_profile(json.loads(path.read_text(encoding="utf-8")), as_of=date(2027, 1, 2))
    print(name, "CPU", result.cpu_permitted, "CUDA", result.cuda_permitted)
PY
```
