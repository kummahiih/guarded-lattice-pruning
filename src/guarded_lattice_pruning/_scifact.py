"""Desktop SciFact conversion and tokenization. Only acquisition needs PyArrow."""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from ._minilm_data import DesktopTextAudit, _claim_ids, _lines, _records
from .minilm_preflight import DATA, QRELS
from .minilm_trial import Inputs


# Public SHA-256 values from the Hub's two Parquet pointers at conversion 59b30fe.
_PARQUET = {
    "corpus": "243324b35f03d82bd6d98a5f575966876e86cad7ce16e5333a35b1b793dc4f45",
    "queries": "1c37956c5dc8b810b60302323c24d1a9e79e26411ba8f5ad9d0888642e2a9034",
}


def check_parquet_pins(sources):
    for kind, expected in _PARQUET.items():
        name = f"{kind}/{kind}-00000-of-00001.parquet"
        if sources.get(name) != expected:
            raise ValueError(f"{kind} Parquet SHA-256 mismatch")


def _parquet(raw):
    from pyarrow.parquet import ParquetFile

    with ParquetFile(BytesIO(raw)) as source:
        for batch in source.iter_batches(batch_size=256, use_threads=False):
            yield from batch.to_pylist()


def _record(kind, row):
    key, text = row.get("_id"), row.get("text")
    if (not isinstance(key, str) or not re.fullmatch(r"[0-9]+", key)
            or not isinstance(text, str) or not text.strip()):
        raise ValueError("invalid SciFact ID or text")
    if kind == "corpus":
        title = row.get("title")
        if not isinstance(title, str):
            raise ValueError("invalid SciFact title")
        key, text = "d:" + key, (title + " " + text).strip()
    else:
        key = "q:" + key
    return json.dumps({"id": key, "text": text}, ensure_ascii=False) + "\n"


def _qrels(raw):
    lines = raw.decode("utf-8-sig").splitlines()
    if not lines or lines[0] != "query-id\tcorpus-id\tscore":
        raise ValueError("invalid SciFact judgment header")
    for line in lines[1:]:
        match = re.fullmatch(r"([0-9]+)\t([0-9]+)\t1", line)
        if not match:
            raise ValueError("invalid SciFact judgment")
        yield f"q:{match[1]}\td:{match[2]}\t1\n"


def prepare_scifact(root: Path, download) -> dict[str, str]:
    """Stage private input files. The caller verifies manifests and split counts."""
    data, qrels = root / "data", root / "qrels"
    data.mkdir()
    qrels.mkdir()
    digests = {}
    for kind, expected in _PARQUET.items():
        name = f"{kind}/{kind}-00000-of-00001.parquet"
        raw = download(DATA, name, 8 << 20, dataset=True)
        digests[name] = sha256(raw).hexdigest()
        if digests[name] != expected:
            raise ValueError(f"{kind} Parquet SHA-256 mismatch")
        with (data / f"{kind}.jsonl").open("x", encoding="utf-8") as stream:
            stream.writelines(_record(kind, row) for row in _parquet(raw))
    for name in ("train.tsv", "test.tsv"):
        raw = download(QRELS, name, 128 << 10, dataset=True)
        digests[name] = sha256(raw).hexdigest()
        with (qrels / name).open("x", encoding="utf-8") as stream:
            stream.writelines(_qrels(raw))
    return digests


def read_scifact(root: Path, tokenize) -> Inputs:
    """Rebuild the verified desktop draw and tokenize the original strings."""
    data, qrels = root / "data", root / "qrels"
    audit = DesktopTextAudit()
    claims = {}
    hashes = _records(data / "queries.jsonl", 1109, {}, desktop=audit, originals=claims)
    rows = map(json.loads, _lines(data / "corpus.jsonl", 5183, 64 << 10))
    corpus = {row["id"]: row["text"] for row in rows}
    train = {line.partition("\t")[0] for line in _lines(qrels / "train.tsv", 919, 512)}
    judgments = defaultdict(list)
    for line in _lines(qrels / "test.tsv", 339, 512):
        query, doc, grade = line.split("\t")
        judgments[query].append((doc, int(grade)))
    calibration, validation, queries = _claim_ids(train, judgments, hashes, desktop=audit)

    def encode(ids, records):
        return {key: tuple(tokenize(records[key])) for key in ids}

    return Inputs(encode(calibration, claims), encode(validation, claims),
                  encode(queries, claims), encode(sorted(corpus), corpus),
                  {q: tuple(pairs) for q, pairs in judgments.items()})
