"""Offline evidence consistency for the Linux CPU NumPy profile.

No package discovery, signature verification, advisory lookups or execution.
The caller supplies decoded local records and an explicit assessment date.
"""

from datetime import date
import re
from typing import NamedTuple
from urllib.parse import urlsplit

from ._profile import (
    artifact_holds, is_https, is_text, manual_holds, parse_date, review_holds, wheel_matches,
)


# These roles apply to this OpenBLAS wheel family, even if a dependency edge
# was omitted from the report. Tooling is inventoried outside the runtime.
_REQUIRED = (
    "python", "installer", "numpy", "glibc", "openblas", "libgfortran",
    "libquadmath", "scanner", "verifier",
)

# Stable releases, optionally with a distribution revision or a build suffix.
_VERSION = r"[0-9]+(?:\.[0-9]+)*(?:[-+][0-9a-zA-Z][0-9a-zA-Z.+_-]*)?"


class ProfileReview(NamedTuple):
    holds: tuple[str, ...]
    issues: tuple[tuple[str, tuple[str, ...]], ...]  # artifact, equivalent IDs


def _issue_groups(findings):
    """Connect explicit aliases per artifact. Never merge risk decisions."""
    graph = {}
    malformed = False
    for row in findings:
        if not isinstance(row, dict) or not is_text(row.get("id")):
            malformed = True
            continue
        key = row["id"].strip().upper()
        graph.setdefault(key, set())
        aliases = row.get("aliases", [])
        if not isinstance(aliases, list) or not all(map(is_text, aliases)):
            malformed = True
            continue
        for alias in aliases:
            alias = alias.strip().upper()
            graph[key].add(alias)
            graph.setdefault(alias, set()).add(key)

    groups = []
    while graph:
        pending = [next(iter(graph))]
        group = set()
        while pending:
            key = pending.pop()
            if key not in group:
                group.add(key)
                pending.extend(graph.pop(key))
        groups.append(tuple(sorted(group)))
    return groups, malformed


def _inventory_holds(profile, items, as_of):
    for name in _REQUIRED:
        if name not in items:
            yield f"missing {name}"
    if not wheel_matches(profile, items.get("python"), items.get("numpy"), "numpy"):
        yield "missing or mismatched NumPy wheel, ABI or platform"

    seen = set()
    for name, item in items.items():
        if not is_text(name) or not isinstance(item, dict):
            yield "invalid inventory entry"
            continue
        for reason in artifact_holds(item, items, as_of, version_pattern=_VERSION):
            yield f"{name}: {reason}"
        digest = item.get("sha256")
        if is_text(digest):
            if digest in seen:
                yield f"{name}: duplicate artifact digest"
            seen.add(digest)
            if item.get("published_sha256", digest) != digest:
                yield f"{name}: published digest mismatch"
        revision = item.get("revision")
        if not is_text(revision) or not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", revision):
            yield f"{name}: unpinned source revision"
        if item.get("static_reviewed") is not True:
            yield f"{name}: missing static review"


def check_profile(profile: dict, *, as_of: date) -> ProfileReview:
    """Return all holds and grouped IDs. An empty hold list grants no authority."""
    if not isinstance(profile, dict) or type(as_of) is not date:
        raise TypeError("expected a profile dictionary and a date")
    items = profile.get("artifacts")
    if not isinstance(items, dict):
        items = {}
    holds = [
        *manual_holds(profile),
        *review_holds(profile, parse_date(profile.get("reviewed_on")), as_of),
        *_inventory_holds(profile, items, as_of),
    ]
    if profile.get("decision") != "reviewed":
        holds.append("missing or held review decision")
    feeds = profile.get("advisories")
    if isinstance(feeds, dict) and len({urlsplit(s).hostname for s in feeds if is_https(s)}) < 2:
        holds.append("need two distinct advisory sources")

    # Each original row has already been checked, including conflicting
    # reports for a single issue. Deduplication is only for reconciliation.
    issues = []
    raw_count = 0
    for name, item in items.items():
        if not is_text(name) or not isinstance(item, dict):
            continue
        rows = item.get("findings")
        if not isinstance(rows, list):
            continue
        raw_count += len(rows)
        groups, malformed = _issue_groups(rows)
        issues.extend((name, group) for group in groups)
        if malformed:
            holds.append(f"{name}: invalid finding ID or aliases")

    for field, actual in (("artifact_count", len(items)), ("checked_count", len(items)),
                          ("finding_count", raw_count), ("issue_count", len(issues))):
        if type(profile.get(field)) is not int or profile[field] != actual:
            holds.append(f"{field} mismatch")
    return ProfileReview(tuple(holds), tuple(sorted(issues)))
