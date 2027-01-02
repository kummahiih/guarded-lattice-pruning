"""Shared checks for offline artifact, advisory and exception records."""

from datetime import date
import re
from urllib.parse import urlsplit


def is_text(value):
    return isinstance(value, str) and bool(value.strip())


def _digest(value):
    return is_text(value) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def parse_date(value):
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def is_https(value):
    if not is_text(value) or any(c.isspace() for c in value):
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
    start, end = parse_date(finding.get("issued")), parse_date(finding.get("expires"))
    return (
        all(is_text(finding.get(key)) for key in ("id", "owner", "evidence", "controls"))
        and finding.get("disposition") == "exception"
        and finding.get("malicious") is False and finding.get("known_exploited") is False
        and finding.get("sha256") == digest
        and start and end and start <= as_of < end and (end - start).days <= 30
    )


def artifact_holds(item, inventory, as_of, *, version_pattern=r"[0-9][A-Za-z0-9.+_-]*"):
    if not all(is_text(item.get(k)) for k in ("filename", "revision", "license")):
        yield "incomplete artifact identity"
    version = item.get("version")
    if not is_text(version) or not re.fullmatch(version_pattern, version):
        yield "unpinned version"
    origins = item.get("origins")
    if not (isinstance(origins, list) and len(origins) == 1 and is_https(origins[0])
            and urlsplit(origins[0]).path.split("/")[-1] == item.get("filename")):
        yield "missing or ambiguous origin"
    digest, proof = item.get("sha256"), item.get("provenance")
    if not (_digest(digest) and isinstance(proof, dict) and proof.get("verified") is True
            and is_text(proof.get("signer")) and proof["signer"] == item.get("expected_signer")
            and proof.get("subject") == item.get("filename") and proof.get("sha256") == digest):
        yield "unverified digest or provenance mismatch"
    requires = item.get("requires")
    if not isinstance(requires, list) or not all(map(is_text, requires)):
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


def manual_holds(record):
    holds = record.get("holds")
    if not isinstance(holds, list) or not all(map(is_text, holds)):
        yield "missing review disposition"
    else:
        yield from holds


def review_holds(profile, reviewed, as_of):
    until = parse_date(profile.get("valid_until"))
    if not (reviewed and until and reviewed <= as_of <= until):
        yield "missing or stale review"
    feeds = profile.get("advisories")
    if not isinstance(feeds, dict) or len(feeds) < 2:
        yield "missing advisory sources"
    else:
        for source, snapshot in feeds.items():
            if not (is_https(source) and isinstance(snapshot, dict) and reviewed
                    and parse_date(snapshot.get("date")) == reviewed
                    and _digest(snapshot.get("sha256")) and snapshot.get("verified") is True):
                yield "unverified or stale advisory snapshot"


def wheel_matches(profile, python, wheel, package):
    """The initial scope is a standard CPython 3 wheel with an exact platform tag."""
    if not isinstance(python, dict) or not isinstance(wheel, dict):
        return False
    version = python.get("version")
    if not is_text(version) or not re.fullmatch(r"3\.[0-9]+\.[0-9]+", version):
        return False
    abi = "cp3" + version.split(".")[1]
    platform = profile.get("platform")
    return (
        profile.get("abi") == python.get("abi") == abi and is_text(platform)
        and wheel.get("filename") == f"{package}-{wheel.get('version')}-{abi}-{abi}-{platform}.whl"
    )
