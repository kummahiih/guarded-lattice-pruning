"""Read the GPU-02 Ubuntu environment as data without importing its packages.

Run from the repository root with /usr/bin/python3 -I -B -S tools/verify_desktop.py.
Local RECORD consistency cannot authenticate wheels or grant execution approval.
"""

import base64
import csv
from email.parser import BytesHeaderParser
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys


SITE = Path("lib/python3.14/site-packages")


def _name(value):
    return re.sub(r"[-_.]+", "-", value).lower()


def _regular(env, relative):
    """Allow relative entries for scripts in env/bin without following links."""
    relative = Path(relative)
    if relative.is_absolute() or not relative.parts:
        raise ValueError("invalid path")
    current = env / SITE
    for part in relative.parts:
        if part == "..":
            if current == env:
                raise ValueError("path leaves environment")
            current = current.parent
        else:
            current /= part
            if current.is_symlink():
                raise ValueError("link in path")
    if not stat.S_ISREG(current.lstat().st_mode):
        raise ValueError("expected regular file")
    return current


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.digest()


def _check_rows(env, record, listed, samples, counts):
    with record.open(encoding="utf-8", newline="") as stream:
        for entry, checksum, size in csv.reader(stream, strict=True):
            if not checksum and entry.endswith(".pyc"):
                continue
            try:
                path = _regular(env, entry)
            except FileNotFoundError:
                counts["missing"] += 1
                continue
            except (ValueError, OSError):
                counts["unsafe"] += 1
                continue
            if path in listed:
                counts["inventory_errors"] += 1
                continue
            listed.add(path)
            if not checksum and path == record:
                continue
            if not checksum.startswith("sha256="):
                counts["unhashed"] += 1
                continue
            digest = _digest(path)
            encoded = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
            if checksum != "sha256=" + encoded or (size and size != str(path.stat().st_size)):
                counts["mismatched"] += 1
            counts["checked"] += 1
            if re.search(r"\.so(?:\.\d+)*$", path.name):
                counts["native"] += 1
            if entry in samples and samples[entry] == digest.hex():
                del samples[entry]


def verify(env, expected, sources=None, hooks=None):
    """Check distribution versions, installed SHA-256 records and source samples."""
    env = env.resolve(strict=True)
    site = env / SITE
    if site.resolve(strict=True) != site or not site.is_dir():
        raise ValueError("unexpected site directory")
    counts = dict.fromkeys((
        "distributions", "checked", "native", "mismatched", "missing", "unsafe",
        "unhashed", "untracked", "inventory_errors", "source_errors", "startup_errors",
    ), 0)
    observed, listed = set(), set()
    samples = dict(sources or {})
    for info in site.glob("*.dist-info"):
        try:
            meta = _regular(env, info.name + "/METADATA")
            with meta.open("rb") as stream:
                headers = BytesHeaderParser().parsebytes(stream.read(1024 * 1024))
            name = _name(headers.get("Name", ""))
            if name in observed or name not in expected or headers.get("Version") != expected[name]:
                counts["inventory_errors"] += 1
            observed.add(name)
            counts["distributions"] += 1
            record = _regular(env, info.name + "/RECORD")
            _check_rows(env, record, listed, samples, counts)
        except (csv.Error, ValueError, OSError):
            counts["inventory_errors"] += 1
    counts["inventory_errors"] += len(expected.keys() - observed)
    counts["source_errors"] = len(samples)
    if hooks is not None:
        counts["startup_errors"] = len(set(hooks) ^ {p.name for p in site.glob("*.pth")})

    def unreadable(error):
        raise error

    for root, dirs, files in os.walk(site, onerror=unreadable):
        for directory in dirs:
            if (Path(root) / directory).is_symlink():
                counts["unsafe"] += 1
        for filename in files:
            if not filename.endswith(".pyc") and Path(root) / filename not in listed:
                counts["untracked"] += 1
    return counts


def main():
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
        raise SystemExit("Use /usr/bin/python3 -I -B -S tools/verify_desktop.py")
    try:
        profile = Path("doc/results/gpu-02/desktop.json")
        record = json.loads(profile.read_text(encoding="utf-8"))
        expected = {_name(item["distribution"]): item["version"]
                    for item in record["artifacts"].values() if "distribution" in item}
        hooks = record["virtual_environment"]["reported_pth_files"]
        counts = verify(Path("env"), expected, record["source_samples"], hooks)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Desktop inputs unavailable or invalid ({type(error).__name__})") from None
    print(json.dumps(counts, sort_keys=True))
    return int(any(v for k, v in counts.items() if k not in ("distributions", "checked", "native")))


if __name__ == "__main__":
    sys.exit(main())
