"""Verify the inventory and bytes of one immutable local artifact snapshot.

The caller supplies a separately authenticated SHA-256 pin for the manifest
and keeps the staging tree read-only from before verification through use.
The manifest and staging paths must have trusted parents. This check does
not protect against concurrent writers or establish rights by itself.

Only the manifest is parsed. Staged metadata, tokenizer contents, tensor
headers, offsets, dtypes and shapes still require separate preflight checks.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import NamedTuple


_MANIFEST_BYTES = 64 << 10
_METADATA_BYTES = 16 << 20
_CHUNK_BYTES = 64 << 10

# Use stock model names. A suffix alone would admit adapters or custom metadata.
_MODEL_NAMES = {
    "weights": r"model(?:-[0-9]{5}-of-[0-9]{5})?\.safetensors",
    "index": r"model\.safetensors\.index\.json",
    "config": r"config\.json",
    "tokenizer": (
        r"(?:tokenizer|tokenizer_config|special_tokens_map|added_tokens|vocab)"
        r"\.json|(?:merges|vocab)\.txt"
    ),
}
_DATA_NAMES = {
    role: r"[A-Za-z0-9_-]+\.(?:jsonl|tsv)" for role in ("corpus", "queries", "qrels")
}


class ArtifactLimits(NamedTuple):
    max_files: int
    max_file_bytes: int
    max_total_bytes: int


_PILOT = ArtifactLimits(64, 512 << 20, 512 << 20)


class ArtifactFile(NamedTuple):
    path: str
    role: str
    size_bytes: int
    sha256: str


class VerifiedSnapshot(NamedTuple):
    """The authenticated manifest identity and complete, path-sorted inventory."""

    kind: str
    source: str
    revision: str
    license: str
    license_review: str
    limits: ArtifactLimits
    files: tuple[ArtifactFile, ...]
    manifest_sha256: str

    @property
    def total_bytes(self):
        return sum(file.size_bytes for file in self.files)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _integer(token, max_digits=9):
    if len(token) > max_digits or not re.fullmatch(r"[0-9]+", token):
        raise ValueError("expected a bounded unsigned integer")
    return int(token)


def _parse_json(raw, *, max_digits=9):
    # Bound nesting before recursive decoding, including for metadata.
    text = raw.decode("utf-8")
    depth = 0
    quoted = escaped = False
    for char in text:
        if escaped:
            escaped = False
        elif quoted and char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif not quoted and char in "[{":
            depth += 1
            if depth > 3:
                raise ValueError("JSON nesting exceeds three levels")
        elif not quoted and char in "]}":
            depth -= 1
    return json.loads(
        text, object_pairs_hook=_unique_keys, parse_int=lambda s: _integer(s, max_digits),
        parse_float=_integer, parse_constant=_integer,
    )


def _fields(value, names):
    if not isinstance(value, dict) or value.keys() != set(names):
        raise ValueError(f"expected exactly these fields: {', '.join(names)}")


def _check_digest(value):
    if type(value) is not str or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("expected a lowercase hexadecimal SHA-256 digest")


def _check_path(file, kind):
    # Inspect literal components before any filesystem normalization. The
    # portable ASCII subset excludes Unicode aliases, drives and traversal.
    path = file.path
    if not isinstance(path, str) or len(path) > 240:
        raise ValueError("invalid artifact path")
    parts = path.split("/")
    names = _MODEL_NAMES if kind == "model" else _DATA_NAMES
    if len(parts) > 8 or any(not re.fullmatch(r"[A-Za-z0-9_-]+", p) for p in parts[:-1]):
        raise ValueError("invalid artifact path")
    if not isinstance(file.role, str) or file.role not in names:
        raise ValueError("unknown role for artifact path")
    if not re.fullmatch(names[file.role], parts[-1]):
        raise ValueError("forbidden artifact path or role")
    for part in parts:
        if re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", part.partition(".")[0].upper()):
            raise ValueError("reserved device name in artifact path")


def _manifest_entries(data, kind, caps):
    """Validate identities and resource limits. Each profile must check paths before use."""
    _fields(data, ("kind", "source", "revision", "license", "license_review", "limits", "files"))
    if data["kind"] != kind:
        raise ValueError("expected a separate manifest for the requested artifact kind")
    for key in ("source", "revision", "license", "license_review"):
        value = data[key]
        if not isinstance(value, str) or not value.isprintable() or not value.strip():
            raise ValueError(f"missing or invalid {key}")
    component = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}"
    if not re.fullmatch(f"{component}/{component}", data["source"]):
        raise ValueError("expected owner/repository source")
    revision = data["revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or revision == "0" * 40:
        raise ValueError("expected full commit revision")

    _fields(data["limits"], ArtifactLimits._fields)
    limits = ArtifactLimits(**data["limits"])
    for value, cap in zip(limits, caps, strict=True):
        if type(value) is not int or not 1 <= value <= cap:
            raise ValueError("invalid limit or profile cap exceeded")
    entries = data["files"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= limits.max_files:
        raise ValueError("invalid manifest file count")

    files = []
    for entry in entries:
        _fields(entry, ArtifactFile._fields)
        file = ArtifactFile(**entry)
        if not isinstance(file.path, str) or not isinstance(file.role, str):
            raise ValueError("invalid artifact path or role")
        _check_digest(file.sha256)
        if type(file.size_bytes) is not int or not 0 <= file.size_bytes <= limits.max_file_bytes:
            raise ValueError("invalid size or per-file limit exceeded")
        files.append(file)
    if sum(file.size_bytes for file in files) > limits.max_total_bytes:
        raise ValueError("aggregate byte limit exceeded")
    return limits, tuple(sorted(files))


def _validate_manifest(data, kind):
    if kind not in ("model", "dataset"):
        raise ValueError("expected a model or dataset manifest")
    limits, files = _manifest_entries(data, kind, _PILOT)
    for file in files:
        _check_path(file, kind)
        if kind == "model" and file.role != "weights" and file.size_bytes > _METADATA_BYTES:
            raise ValueError("metadata file exceeds 16 MiB")
    return limits, files


def _check_type(path, *, directory=False):
    info = path.lstat()
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError("reparse points are forbidden")
    if directory:
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError("expected a directory without links")
    elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("expected a regular file without links")
    return info.st_size


def _check_inventory(root, files):
    # Build only the directories implied by approved paths. Check every
    # parent before descending, without collecting an unbounded live listing.
    directories = {}
    for file in files:
        parts = file.path.split("/")
        for i, name in enumerate(parts):
            parent = "/".join(parts[:i])
            children = directories.setdefault(parent, {})
            key = name.lower()
            if key in children and (children[key] != name or i == len(parts) - 1):
                raise ValueError("duplicate or colliding path")
            children[key] = name

    for parent, children in sorted(directories.items()):
        folder = root / parent
        _check_type(folder, directory=True)
        expected = set(children.values())
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.name not in expected:
                    raise ValueError("unexpected entry in staging directory")
                expected.remove(entry.name)
        if expected:
            raise ValueError(f"missing staging entry: {min(expected)}")


def _verify_file(root, file):
    path = root / file.path
    remaining = file.size_bytes
    if _check_type(path) != remaining:
        raise ValueError(f"length mismatch: {file.path}")
    digest = hashlib.sha256()
    # The approved lengths already fit both byte caps. Read at most one
    # extra byte to detect overflow even if the stat result was misleading.
    with path.open("rb", buffering=0) as stream:
        while chunk := stream.read(min(_CHUNK_BYTES, remaining + 1)):
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError(f"length mismatch: {file.path}")
            digest.update(chunk)
    if remaining:
        raise ValueError(f"length mismatch: {file.path}")
    if digest.hexdigest() != file.sha256:
        raise ValueError(f"SHA-256 mismatch: {file.path}")


def _read_manifest(root, manifest, trusted_sha256):
    _check_digest(trusted_sha256)
    _check_type(root, directory=True)
    size = _check_type(manifest)
    if manifest.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
        raise ValueError("manifest must be outside the staging directory")
    if size > _MANIFEST_BYTES:
        raise ValueError("manifest exceeds 64 KiB")
    with manifest.open("rb") as stream:
        raw = stream.read(_MANIFEST_BYTES + 1)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != trusted_sha256:
        raise ValueError("manifest length or trusted SHA-256 mismatch")
    return raw


def verify_artifact_manifest(
    root: str | Path, manifest_path: str | Path, *, kind: str, trusted_sha256: str,
) -> VerifiedSnapshot:
    """Check one staging tree against an independently pinned external manifest.

    Pass kind="model" or kind="dataset" and the lowercase SHA-256 of the
    exact UTF-8 manifest bytes from the corresponding review. Never derive
    this approval from the staging tree. Raise ValueError on rejection.
    """
    root, manifest = Path(root), Path(manifest_path)
    try:
        data = _parse_json(_read_manifest(root, manifest, trusted_sha256))
        limits, files = _validate_manifest(data, kind)
        _check_inventory(root, files)
        for file in files:
            _verify_file(root, file)
    except OSError as error:
        raise ValueError("cannot read local artifact inventory") from error

    return VerifiedSnapshot(
        kind, data["source"], data["revision"], data["license"],
        data["license_review"], limits, files, trusted_sha256,
    )
