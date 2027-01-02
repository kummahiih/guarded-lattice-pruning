"""Private development receipts detect drift. They do not grant GLP-24 approval."""

from dataclasses import asdict
from hashlib import file_digest, sha256
import json
from pathlib import Path

from ._minilm_data import DesktopTextAudit, check_splits
from ._scifact import check_parquet_pins
from .artifact_manifest import verify_artifact_manifest
from .framework_profile import _RUNTIME, check_local_bert
from .minilm_preflight import DATA, MODEL, QRELS, _MINILM, _check_model


_FILES = {
    "model": (MODEL, {"config.json": "config", "model.safetensors": "weights",
                      "vocab.txt": "tokenizer"}),
    "data": (DATA, {"corpus.jsonl": "corpus", "queries.jsonl": "queries"}),
    "qrels": (QRELS, {"train.tsv": "qrels", "test.tsv": "qrels"}),
}
_DEV = "Desktop development only, no independent review"


def cache_root():
    root = Path.home() / ".local/share/guarded-lattice-pruning/glp25"
    if root.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("the desktop cache must be outside the repository")
    return root


def _receipt(root, name):
    (source, revision), roles = _FILES[name]
    entries = []
    for path, role in roles.items():
        target = root / name / path
        with target.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        entries.append(dict(path=path, role=role, size_bytes=target.stat().st_size, sha256=digest))
    model = name == "model"
    manifest = dict(kind="model" if model else "dataset", source=source, revision=revision,
                    license="Apache-2.0" if model else "CC-BY-SA-4.0", license_review=_DEV,
                    limits=dict(max_files=len(roles), max_file_bytes=128 << 20,
                                max_total_bytes=128 << 20), files=entries)
    raw = json.dumps(manifest, sort_keys=True).encode()
    (root / f"{name}.json").write_bytes(raw)
    return sha256(raw).hexdigest()


def _verify(root, name, pin):
    manifest = root / f"{name}.json"
    directory = root / name
    if name == "model":
        snapshot = check_local_bert(dict(_RUNTIME, tokenizer_class="BertTokenizer"),
                                    directory, manifest, trusted_sha256=pin)
        _check_model(directory, snapshot, _MINILM)
    else:
        snapshot = verify_artifact_manifest(directory, manifest, kind="dataset", trusted_sha256=pin)
    if ((snapshot.source, snapshot.revision) != _FILES[name][0]
            or snapshot.license_review != _DEV):
        raise ValueError("wrong desktop source or revision")
    return snapshot


def _inspect(root, pins, sources, dataset):
    if not dataset:
        _verify(root, "model", pins["model"])
        return {}, {}
    check_parquet_pins(sources)
    data = _verify(root, "data", pins["data"])
    labels = _verify(root, "qrels", pins["qrels"])
    if data.total_bytes + labels.total_bytes > 128 << 20:
        raise ValueError("SciFact exceeds the trial limit")
    audit = DesktopTextAudit()
    splits = check_splits(root / "data", data, root / "qrels", labels, fixture=False, desktop=audit)
    return {s.name: s.sha256 for s in splits}, asdict(audit)


def _show_counts(audit):
    print(f"SciFact checked: {audit['formatting_rows']} rows with formatting marks or controls, "
          f"{audit['repeated_articles']} repeated article texts, all 5183 document IDs retained",
          flush=True)
    print(f"SciFact claims: excluded {audit['train_test_matches']} train matches to test and "
          f"{audit['repeated_train_claims']} other repeated train claims. "
          f"Kept all 300 test IDs including {audit['repeated_test_claims']} repeated texts.",
          flush=True)


def record(root, sources, *, dataset):
    names = ("data", "qrels") if dataset else ("model",)
    pins = {name: _receipt(root, name) for name in names}
    splits, audit = _inspect(root, pins, sources, dataset)
    contents = dict(pins=pins, splits=splits, source_sha256=sources)
    if dataset:
        contents["text_audit"] = audit
        _show_counts(audit)
    (root / "receipt.json").write_text(json.dumps(contents, sort_keys=True), encoding="utf-8")


def verify(root, *, dataset):
    path = root / "receipt.json"
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 8192:
        raise ValueError("missing or invalid receipt, run tools/prepare_minilm.py first")
    receipt = json.loads(path.read_bytes())
    splits, audit = _inspect(root, receipt["pins"], receipt["source_sha256"], dataset)
    stored = receipt.get("text_audit", audit)
    if dataset and isinstance(stored, dict) and stored.keys() == {"formatting_rows", "repeated_articles"}:
        # Older successful checks rejected all duplicate claims.
        stored = asdict(DesktopTextAudit(**stored))
    if receipt["splits"] != splits or stored != audit:
        raise ValueError("SciFact split identities or text counts changed")
    if dataset:
        # Older receipts predate the aggregate counters. Always use rechecked data.
        receipt["text_audit"] = audit
        _show_counts(audit)
    return receipt
