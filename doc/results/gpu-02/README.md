# GPU-02 · Optional PyTorch environment review

**2 January 2027 · Both targets on hold.** The [desktop follow-up](desktop.md) covers the Ubuntu system used for development. The assessment below covers the separate Debian worker. The standard-library tests run with site packages disabled. They establish no permission to import torch. No package, scanner, driver utility, model or CUDA code was installed or run for this assessment.

| Target | Observed on the test host | What would lift the hold |
|---|---|---|
| CPU tensor tests | No torch distribution or import directory in the selected Python environment. No approved interpreter image, installer or complete wheel and native inventory. | Authenticate an isolated image, interpreter and installer. Verify one exact torch build and its full closure against independent evidence. Close the scanner and advisory gaps below and obtain execution approval. |
| CUDA | No visible NVIDIA device nodes, kernel module record, driver version, toolkit or CUDA library set. The example desktop in the memory plan does not identify a target. | In addition to the build review, obtain the actual device family and architecture, signed driver package, matching kernel and user libraries, and verified runtime and math libraries. Review the exact combination against vendor support and security tables. |

For a CUDA build used on CPU, review every library required at import even if the driver is absent. A CPU-only build can meet the portable requirement independently. A later paired measurement needs the same reviewed build on both sides. No exception was granted.

## Host evidence

The [local record](profile.json) contains three directly hashed artifacts and explicit holds. Omitted fields are unknown. The platform tag describes the candidate wheel. The host reported Linux 6.18.64 x86-64, Debian 13.7, CPython 3.12.16 built 8 December 2026 with Clang 23.1.3, ABI `cpython-312-x86_64-linux-gnu`. With `python3 -B -S`, inspected interpreter configuration, OS text records, standard site directories, distribution metadata, file bytes and visible device and library names. No package resolver, startup hook or device probe was needed. Visibility is limited to this worker.

- [CPython 3.12.16](https://www.python.org/downloads/release/python-31216/) is a [PSF-licensed](https://docs.python.org/3.12/license.html) source-only release from 25 October 2026 addressing CVE-2026-115557 among others. The source XZ digest is `b5796915dc45ff745cfb4e990a7e7c93d6f546328a102ce31448d69ebc37575c`. The interpreter's build revision, image digest and source-to-binary attestation are missing.
- The libc banner reports Debian 2.41-12+deb13u6. The [Debian tracker](https://security-tracker.debian.org/tracker/source-package/glibc) lists this security build and open trixie issues including CVE-2026-148716. Reconcile the signed package inventory, [licenses](https://sources.debian.org/copyright/license/glibc/2.41-12+deb13u6/) and applicability. Embedded strings suggest [OpenSSL 3.5.10](https://openssl-library.org/news/openssl-3.5-notes/) (1 December, Apache-2.0) and [Expat 2.11.0](https://github.com/libexpat/libexpat/releases/tag/R_2_11_0) (23 November, MIT). Verify these and the compression and compiler runtimes against the image build manifest.
- The installed pip 26.3 origin metadata quotes the [PyPI wheel](https://pypi.org/project/pip/26.3/) SHA-256 `f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13` (2 November, MIT plus vendored terms). The same-named **ensurepip** wheel has different bytes, as recorded in the JSON. Obtain the distributor's patch or repackaging evidence and verify both artifacts independently. The difference alone does not establish tampering. [PYSEC-2026-3721](https://osv.dev/vulnerability/PYSEC-2026-3721) (29 July, updated 10 September, CVE-2026-13346) lists 26.2 as fixed. This leaves the actual vendored inventory and other advisories open.

Of 130 ambient distribution records, the [torch source manifest](https://github.com/pytorch/pytorch/blob/v2.16.0/tools/metadata/dependencies.py) overlaps with typing-extensions, setuptools and SymPy, which in turn requires mpmath. Filelock, NetworkX, Jinja2 and fsspec were absent. Build settings can add requirements. Inspect the exact wheel metadata, markers, hooks and native imports before determining the final inventory. These observed hashes cover **only the named files**, including METADATA where indicated. Original wheels, publishers and revisions remain unverified.

| Local file or distribution metadata | License indication | SHA-256 |
|---|---|---|
| ELF loader `ld-linux-x86-64.so.2` | glibc notices | `b2df024c2ba0a5885e975534a53531a4af5294a1427deb5518ceea2280e8fdd5` |
| `_ssl` extension | PSF / OpenSSL | `5a39a714bce71efb446b3e63c935838e6dd37c71597895e04a8769e6faf870b5` |
| `pyexpat` extension | PSF / Expat | `7bd8aa49e4be028e90668128a1ba21eb9b773e66ecb17e3eb6c83df7068bba6d` |
| typing_extensions 4.16.0 METADATA | PSF-2.0 | `b05084ca1d50879865178d9fff9fabeab61bdfb1f361bfbde95421ffc8f9be46` |
| setuptools 84.2.1 METADATA | MIT | `24939b84ead30ff4581918c8d5a95aafd377f6a8afc61f30ea18358a8786bfa4` |
| [SymPy 1.14.0](https://pypi.org/project/sympy/1.14.0/) METADATA | BSD | `b756c2fbfd5be05ac5bdb0ebca61f55618f30f633ed92d88a5687429313a7595` |
| [mpmath 1.3.0](https://pypi.org/project/mpmath/1.3.0/) METADATA | BSD | `44b66ea444b9c0d19ae94815d356bf047ae6b680c19268b5c265687cd6a81406` |
| [NumPy 2.3.5](https://pypi.org/project/numpy/2.3.5/) METADATA | BSD plus bundled notices | `6002f29765e5bc1a3be4a1b92ed56b64968a0fecba73e7f81cd536d0c40f4fa3` |
| NumPy OpenBLAS `libscipy_openblas64_-fdde5778.so` | BSD-3-Clause and LAPACK terms | `ee2039cf13a45e1e89f04d0cea9585657d93ffaa425594e1935161013fdf4e12` |
| NumPy libgfortran `5.0.0` | GPL-3.0-or-later with GCC exception 3.1 | `c6090048eccc763522c12ef016f81da6b627cb3a044f55cf0479a839c41c0980` |
| NumPy libquadmath `0.0.0` | LGPL-2.1-or-later | `6ed5137f412781ad7863439fb543613f620b43c32b63292a0029246162f5bbc6` |

Ambient NumPy and its native libraries are outside the minimal tensor proposal. The site also contains a `distutils-precedence.pth` startup hook. Exclude unrelated packages and hooks from the isolated profile. No general approval of the worker or the GLP-18 numerical stack follows.

## Candidate metadata checked on 2 January 2027

These are registry observations for Linux x86-64. None of these wheels was supplied, downloaded or authenticated. They do not form a lock.

| Registry artifact | Upload date | Published SHA-256 |
|---|---|---|
| [torch-2.16.0-cp312-cp312-manylinux_2_28_x86_64.whl](https://pypi.org/project/torch/2.16.0/) | 17 Dec 2026 | `a65d916fa7979bbd29200201754b53eeda68d6028b3ba93cff1efb6aea5ac56d` |
| [nvidia_cuda_runtime-13.2.86-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl](https://pypi.org/project/nvidia-cuda-runtime/13.2.86/) | 16 Jul 2026 | `3498247680dfddce31bad102af7e3e26fc795342a3cac64722bb0fa95e7f60f0` |
| [nvidia_cublas-13.4.3.11-py3-none-manylinux_2_27_x86_64.whl](https://pypi.org/project/nvidia-cublas/13.4.3.11/) | 28 Oct 2026 | `56682374ec2a1c386b20308a834ebb346c438db29db143e6e75b70b1b0009eea` |
| [nvidia_cusolver-12.2.0.11-py3-none-manylinux_2_27_x86_64.whl](https://pypi.org/project/nvidia-cusolver/12.2.0.11/) | 16 Jul 2026 | `fab5778f6769947389a1a6abc07e635576825a08c0ffc68c3ae7f1392c794b42` |

**Torch.** The [2.16.0 release](https://github.com/pytorch/pytorch/releases/tag/v2.16.0) points to [27e20e8](https://github.com/pytorch/pytorch/commit/27e20e8715c941909a0fabc8d9efb408936a04b1). PyPI identifies a separate [publishing workflow](https://github.com/pytorch/test-infra/blob/0d7f1347ad1d1cdf05dd569b8df193ec051778f7/.github/workflows/release-pypi.yml). Verify the signed subject, workflow and build linkage. Review Apache-2.0 including LLVM exception, BSD-2/3, BSL-1.0, ISC, MIT and Zlib notices. Check MKL 2026.2.0, oneDNN 3.14.1, OpenMP, C++ runtime, CUDA toolkit and pathfinder packages, cuDNN, cuSPARSELt, NCCL, Triton and any additional linked or vendored components against actual bytes. [GHSA-v32g-mr63-3j83](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83) (10 November 2026, high) lists affected versions from 2.14.0 and a patch in 2.15.0. Reconcile the range and fix with upstream. Checkpoint loading is outside this optimizer. No finding was suppressed.

**CUDA.** [NVIDIA 13.2 Update 2](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-toolkit-release-notes/index.html) lists runtime 13.2.86, cuSOLVER 12.2.0.11 and cuBLAS 13.4.1.3. PyTorch specifies **13.4.3.11** for its Linux CUDA 13.2 wheels after numerical fixes. A toolkit label cannot establish the shipped versions. The NVIDIA wheel listings report no Trusted Publishing. Require independent publisher and source evidence and check individual [toolkit and driver terms](https://docs.nvidia.com/cuda/archive/13.2.2/eula/index.html). cuBLAS declares NVIDIA proprietary terms. Runtime and solver wheel notices remain unverified.

**Driver.** The [CUDA 13.x compatibility floor](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) is branch 580 with feature, architecture and PTX limitations. The toolkit's Linux driver 595.71.05 is a reference only. [NVIDIA 5950](https://github.com/NVIDIA/product-security/blob/main/2026/5950/5950.md) (7 December 2026, revised 9 December) reports high CVE-2026-65152 with product-specific fixes. For example, Linux RTX/Quadro R580 lists 580.196.11. Identify the actual product and branch before applying a threshold. [Bulletin 5755](https://github.com/NVIDIA/product-security/blob/main/2026/5755/5755.md) (20 January 2026) covers Nsight components. It cannot clear the runtime or math libraries. Driver version, artifact hash, signer, license acceptance and compatibility remain unknown.

## Scanner and advisory limits

Reused the [bootstrap review](../../13-scanner-bootstrap.md) and its artifact hashes. Rechecked the [OSV-Scanner 2.8.1 release metadata](https://api.github.com/repos/google/osv-scanner/releases/tags/v2.8.1) and [Go manifest](https://github.com/google/osv-scanner/blob/v2.8.1/go.mod). The executable and provenance digests agree with the prior record. Go 1.27.3 warrants review against [GO-2026-7038](https://pkg.go.dev/vuln/GO-2026-7038) (CVE-2026-97050, 8 December, revised 11 December 2026, fixed in 1.27.5 on that branch). Verify a patched build and its actual embedded closure. The [pip-audit 2.10.1](https://pypi.org/project/pip-audit/2.10.1/) wheel digest also agrees. Its [Rich dependency](https://github.com/pypa/pip-audit/blob/v2.10.1/pyproject.toml) needs a closed graph including Pygments ([GHSA-5239-wwwm-4pmq](https://github.com/advisories/GHSA-5239-wwwm-4pmq), 22 March 2026, patched in 2.20.0). Python inventory alone misses native coverage.

Both scanners remain on hold. No trusted image manifest, independent verifier, verified signatures, static archive review, authenticated advisory snapshots or second review were available. The dated links above are manual checks. Before admission, verify those roots, reconcile full package counts, aliases, yanks, malware and vendor notices, check offline positive and negative controls and refresh feeds under the [dependency policy](../../12-dependencies.md). Never combine fallback wheel indexes or infer permission from a schema pass.

## Recheck the recorded decision

From the repository root, replay the snapshot offline.

```sh
PYTHONPATH=src python3 -B -S - <<'PY'
import json
from datetime import date
from pathlib import Path
from guarded_lattice_pruning.gpu_profile import check_profile

record = json.loads(Path("doc/results/gpu-02/profile.json").read_text(encoding="utf-8"))
review = check_profile(record, as_of=date(2027, 1, 2))
print("CPU", review.cpu_permitted, review.cpu_holds)
print("CUDA", review.cuda_permitted, review.cuda_holds)
PY
```

[The miniature](../../../tests/test_gpu_profile.py) illustrates the complete record format with invented receipts. Use one record per installation. The shared inventory counts every declared artifact except the host driver. Record each artifact's exact identity, single HTTPS origin, independent signer expectation, verified subject digest, dependencies and residual findings. Include two dated advisory sources and an explicit review validity window. Only documented lower-risk exceptions can pass, for at most 30 days and strictly before expiry. The CUDA section adds the driver and a dated support decision for that device family, architecture, platform and version tuple. The checker compares supplied records only. It cannot discover omitted dependencies, verify signatures or grant installation authority.
