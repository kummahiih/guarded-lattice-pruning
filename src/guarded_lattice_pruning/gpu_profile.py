"""Offline consistency checks for one optional PyTorch build and its host.

The inputs are local review records, not package metadata to resolve. A pass
means that the recorded evidence agrees. Authentication, native inventory
discovery and authorization to install or run software remain external.
"""

from datetime import date
import re
from typing import NamedTuple

from ._profile import (
    artifact_holds, is_https, is_text, manual_holds, parse_date, review_holds, wheel_matches,
)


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
        if not is_text(name) or not isinstance(item, dict):
            yield "invalid inventory entry"
            continue
        for reason in artifact_holds(item, items, as_of):
            yield f"{name}: {reason}"

    if not wheel_matches(profile, items.get("python"), torch, "torch"):
        yield "missing or mismatched torch wheel, ABI or platform"


def _driver_version(version):
    if is_text(version) and re.fullmatch(r"[0-9]{1,5}(\.[0-9]{1,5}){0,3}", version):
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
    yield from manual_holds(cuda)
    driver = cuda.get("driver")
    if not isinstance(driver, dict):
        yield "missing NVIDIA driver"
        return
    for reason in artifact_holds(driver, items, as_of):
        yield f"driver: {reason}"

    # Runtime, cuBLAS and cuSOLVER are independently versioned. Compare the
    # actual tuple with the one reviewed for this host, not just major numbers.
    matrix = cuda.get("compatibility")
    versions = {name: items[name].get("version") for name in ("torch", *_CUDA_LIBS)
                if isinstance(items.get(name), dict)}
    versions["driver"] = driver.get("version")
    if not (isinstance(matrix, dict) and matrix.get("compatible") is True
            and is_https(matrix.get("source")) and reviewed
            and parse_date(matrix.get("date")) == reviewed
            and matrix.get("platform") == profile.get("platform")
            and all(is_text(cuda.get(key)) and matrix.get(key) == cuda[key]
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
    reviewed = parse_date(profile.get("reviewed_on"))
    common = (
        *manual_holds(profile),
        *review_holds(profile, reviewed, as_of),
        *_inventory_holds(profile, items, as_of),
    )
    cuda = tuple(_cuda_holds(profile, items, reviewed, as_of))
    return ProfileReview(common, common + cuda)
