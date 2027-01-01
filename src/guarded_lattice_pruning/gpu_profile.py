"""Offline consistency checks for one optional PyTorch build and its host.

The inputs are local review records, not package metadata to resolve. A pass
means that the recorded evidence agrees. Authentication, native inventory
discovery and authorization to install or run software remain external.
"""

from datetime import date
import re
from typing import NamedTuple
from urllib.parse import urlsplit


class ProfileReview(NamedTuple):
    cpu_holds: tuple[str, ...]
    cuda_holds: tuple[str, ...]

    @property
    def cpu_permitted(self):
        return not self.cpu_holds

    @property
    def cuda_permitted(self):
        return not self.cuda_holds


_CUDA_LIBS = ("cuda-runtime", "cublas", "cusolver")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _digest(value):
    return _text(value) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _date(value):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _url(value):
    if not _text(value) or any(c.isspace() for c in value):
        return False
    try:
        url = urlsplit(value)
        return url.scheme == "https" and bool(url.hostname) and url.username is None
    except ValueError:
        return False


def _exception(finding, digest, as_of):
    """Only time-limited, artifact-specific lower-risk exceptions can pass."""
    if not isinstance(finding, dict) or finding.get("severity") not in ("low", "medium"):
        return False
    start, end = _date(finding.get("issued")), _date(finding.get("expires"))
    return (
        all(_text(finding.get(key)) for key in ("id", "owner", "evidence", "controls"))
        and finding.get("disposition") == "exception"
        and finding.get("malicious") is False and finding.get("known_exploited") is False
        and finding.get("sha256") == digest
        and start and end and start <= as_of < end and (end - start).days <= 30
    )


def _artifact_holds(item, inventory, as_of):
    if not all(_text(item.get(k)) for k in ("filename", "revision", "license")):
        yield "incomplete artifact identity"
    version = item.get("version")
    if not _text(version) or not re.fullmatch(r"[0-9][A-Za-z0-9.+_-]*", version):
        yield "unpinned version"
    origins = item.get("origins")
    if not (isinstance(origins, list) and len(origins) == 1 and _url(origins[0])
            and urlsplit(origins[0]).path.split("/")[-1] == item.get("filename")):
        yield "missing or ambiguous origin"
    digest, proof = item.get("sha256"), item.get("provenance")
    if not (_digest(digest) and isinstance(proof, dict) and proof.get("verified") is True
            and _text(proof.get("signer")) and proof["signer"] == item.get("expected_signer")
            and proof.get("subject") == item.get("filename") and proof.get("sha256") == digest):
        yield "unverified digest or provenance mismatch"
    requires = item.get("requires")
    if not isinstance(requires, list) or not all(map(_text, requires)):
        yield "missing dependency list"
    else:
        for dependency in requires:
            if dependency not in inventory:
                yield f"missing dependency {dependency}"
    findings = item.get("findings")
    if not isinstance(findings, list):
        yield "missing findings review"
    else:
        for finding in findings:
            if not _exception(finding, digest, as_of):
                yield "unresolved finding or invalid exception"


def _manual_holds(record):
    holds = record.get("holds")
    if not isinstance(holds, list) or not all(map(_text, holds)):
        yield "missing review disposition"
    else:
        yield from holds


def _review_holds(profile, reviewed, as_of):
    until = _date(profile.get("valid_until"))
    if not (reviewed and until and reviewed <= as_of <= until):
        yield "missing or stale review"
    feeds = profile.get("advisories")
    if not isinstance(feeds, dict) or len(feeds) < 2:
        yield "missing advisory sources"
    else:
        for source, snapshot in feeds.items():
            if not (_url(source) and isinstance(snapshot, dict) and reviewed
                    and _date(snapshot.get("date")) == reviewed
                    and _digest(snapshot.get("sha256")) and snapshot.get("verified") is True):
                yield "unverified or stale advisory snapshot"


def _wheel_matches(profile, python, torch):
    """The initial scope is a standard CPython 3 wheel with an exact platform tag."""
    if not isinstance(python, dict) or not isinstance(torch, dict):
        return False
    version = python.get("version")
    if not _text(version) or not re.fullmatch(r"3\.[0-9]+\.[0-9]+", version):
        return False
    abi = "cp3" + version.split(".")[1]
    platform = profile.get("platform")
    return (
        profile.get("abi") == python.get("abi") == abi and _text(platform)
        and torch.get("filename") == f"torch-{torch.get('version')}-{abi}-{abi}-{platform}.whl"
    )


def _inventory_holds(profile, items, as_of):
    count = profile.get("artifact_count")
    if type(count) is not int or count != len(items):
        yield "inventory count mismatch"
    torch = items.get("torch")
    build = torch.get("build") if isinstance(torch, dict) else None
    if build not in ("cpu", "cuda"):
        yield "unknown torch build"
    required = ("python", "torch", "cpu-math")
    if build == "cuda":
        # CUDA wheels can load these libraries even for CPU tensor operations.
        required += _CUDA_LIBS
    for name in required:
        if name not in items:
            yield f"missing {name}"
    for name, item in items.items():
        if not _text(name) or not isinstance(item, dict):
            yield "invalid inventory entry"
            continue
        for reason in _artifact_holds(item, items, as_of):
            yield f"{name}: {reason}"

    if not _wheel_matches(profile, items.get("python"), torch):
        yield "missing or mismatched torch wheel, ABI or platform"


def _driver_version(version):
    if _text(version) and re.fullmatch(r"[0-9]{1,5}(\.[0-9]{1,5}){0,3}", version):
        numbers = tuple(map(int, version.split(".")))
        return numbers + (0,) * (4 - len(numbers))


def _cuda_holds(profile, items, reviewed, as_of):
    torch = items.get("torch")
    if not isinstance(torch, dict) or torch.get("build") != "cuda":
        yield "CUDA-capable torch build required"
    cuda = profile.get("cuda")
    if not isinstance(cuda, dict):
        yield "missing CUDA host review"
        return
    yield from _manual_holds(cuda)
    driver = cuda.get("driver")
    if not isinstance(driver, dict):
        yield "missing NVIDIA driver"
        return
    for reason in _artifact_holds(driver, items, as_of):
        yield f"driver: {reason}"

    # Runtime, cuBLAS and cuSOLVER are independently versioned. Compare the
    # actual tuple with the one reviewed for this host, not just major numbers.
    matrix = cuda.get("compatibility")
    versions = {name: items[name].get("version") for name in ("torch", *_CUDA_LIBS)
                if isinstance(items.get(name), dict)}
    versions["driver"] = driver.get("version")
    if not (isinstance(matrix, dict) and matrix.get("compatible") is True
            and _url(matrix.get("source")) and reviewed
            and _date(matrix.get("date")) == reviewed
            and matrix.get("platform") == profile.get("platform")
            and all(_text(cuda.get(key)) and matrix.get(key) == cuda[key]
                    for key in ("device_family", "architecture"))
            and matrix.get("versions") == versions):
        yield "missing or mismatched CUDA compatibility evidence"
        return
    actual = _driver_version(driver.get("version"))
    minimum = _driver_version(matrix.get("minimum_driver"))
    if not actual or not minimum or actual < minimum:
        yield "invalid or insufficient driver version"


def check_profile(profile: dict, *, as_of: date) -> ProfileReview:
    """Check a decoded local record at an explicit date, without probing devices.

    Each record describes one installation. Check separate installations with
    separate calls. The driver and host compatibility review apply only to CUDA.
    """
    if not isinstance(profile, dict) or type(as_of) is not date:
        raise TypeError("expected a profile dictionary and a date")
    items = profile.get("artifacts")
    if not isinstance(items, dict):
        items = {}
    reviewed = _date(profile.get("reviewed_on"))
    common = (
        *_manual_holds(profile),
        *_review_holds(profile, reviewed, as_of),
        *_inventory_holds(profile, items, as_of),
    )
    cuda = tuple(_cuda_holds(profile, items, reviewed, as_of))
    return ProfileReview(common, common + cuda)
