"""Check two verified, read-only SciFact conversions without exposing rows."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import NamedTuple
from unicodedata import normalize

from .artifact_manifest import VerifiedSnapshot, _unique_keys


class Split(NamedTuple):
    name: str
    count: int
    sha256: str


def _lines(path, count, limit):
    with path.open("rb") as stream:
        for i, raw in enumerate(iter(lambda: stream.readline(limit + 1), b"")):
            if i >= count or len(raw) > limit:
                raise ValueError("retrieval row or count exceeds limit")
            yield raw.decode("utf-8").removesuffix("\n").removesuffix("\r")


# Drop only these characters from desktop overlap keys, never tokenizer input.
# The pinned SciFact corpus contains three C1 controls and a left-to-right mark.
_FORMATTING = str.maketrans("", "", "\u0082\u0094\u0096\u200e"
                                    "\u00ad\u200b\u200c\u200d\u2060\ufeff")


@dataclass
class DesktopTextAudit:
    formatting_rows: int = 0
    repeated_articles: int = 0
    train_test_matches: int = 0
    repeated_train_claims: int = 0
    repeated_test_claims: int = 0


def _records(path, count, seen, *, desktop=None, originals=None):
    records = {}
    unsupported = set()
    for line in _lines(path, count, 64 << 10):
        row = json.loads(line, object_pairs_hook=_unique_keys)
        if not isinstance(row, dict) or row.keys() != {"id", "text"}:
            raise ValueError("expected retrieval id and text")
        key, text = row["id"], row["text"]
        if (not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", key)
                or key in records or not isinstance(text, str)):
            raise ValueError("invalid or duplicate retrieval record")
        if desktop is not None and not text.isprintable():
            cleaned = text.translate(_FORMATTING)
            desktop.formatting_rows += int(cleaned != text)
            text = cleaned
        canonical = " ".join(normalize("NFKC", text).casefold().split())
        if not canonical:
            raise ValueError(f"{path.name}: empty normalized retrieval text")
        if not canonical.isprintable():
            # Report several distinct code points in one pass without logging rows.
            for char in canonical:
                if not char.isprintable() and len(unsupported) < 16:
                    unsupported.add(ord(char))
            continue
        digest = sha256(canonical.encode()).hexdigest()
        if digest in seen:
            # Only the judgments can distinguish train claims from test claims.
            # Keep their IDs until then. Article–claim matches always fail.
            if desktop is None or seen[digest] != path.name:
                raise ValueError(f"{path.name}: overlapping normalized retrieval text with {seen[digest]}")
            if path.name == "corpus.jsonl":
                desktop.repeated_articles += 1
        seen[digest] = path.name
        records[key] = digest
        if originals is not None:
            originals[key] = row["text"]
    if unsupported:
        codes = ", ".join(f"U+{value:04X}" for value in sorted(unsupported))
        raise ValueError(f"{path.name}: unsupported retrieval characters {codes}")
    return records


def _judgments(path, count, claims, corpus):
    pairs = set()
    for line in _lines(path, count, 512):
        fields = line.split("\t")
        if len(fields) != 3 or fields[2] != "1":
            raise ValueError("expected binary SciFact qrels")
        query, doc = fields[:2]
        if query not in claims or doc not in corpus or (query, doc) in pairs:
            raise ValueError("unknown or duplicate qrels pair")
        pairs.add((query, doc))
    return {query for query, _ in pairs}, len(pairs)


def _claim_ids(train, test, claims, *, desktop, fixture=False):
    """Reserve every test ID and select disjoint train texts in the frozen order."""
    ordered = sorted(train, key=lambda key: sha256(f"2401:{key}".encode()).digest())
    cutoff, end = (1, 2) if fixture else (512, 640)
    if desktop is not None:
        held = {claims[key] for key in test}
        desktop.repeated_test_claims = len(test) - len(held)
        selected = {}
        for key in ordered:
            digest = claims[key]
            if digest in held:
                desktop.train_test_matches += 1
            elif digest in selected:
                desktop.repeated_train_claims += 1
            else:
                selected[digest] = key
        ordered = list(selected.values())
        if len(ordered) < end:
            raise ValueError(f"only {len(ordered)} distinct train claims outside test, need {end}")
    return ordered[:cutoff], ordered[cutoff:end], sorted(test)


def _split(name, ids, records):
    digest = sha256(f"{name}\n".encode())
    for key in ids:
        digest.update(f"{key}\t{records[key]}\n".encode())
    return Split(name, len(ids), digest.hexdigest())


def check_splits(data_root: Path, data: VerifiedSnapshot, qrels_root: Path,
                 qrels: VerifiedSnapshot, *, fixture: bool,
                 desktop: DesktopTextAudit | None = None) -> tuple[Split, ...]:
    """Reserve the entire corpus for retrieval. Only train claims enter the draw."""
    if ({f.path: f.role for f in data.files} != {"corpus.jsonl": "corpus", "queries.jsonl": "queries"}
            or {f.path: f.role for f in qrels.files} != {"train.tsv": "qrels", "test.tsv": "qrels"}):
        raise ValueError("unexpected retrieval file roles")
    try:
        seen = {}
        corpus = _records(data_root / "corpus.jsonl", 5183, seen, desktop=desktop)
        claims = _records(data_root / "queries.jsonl", 1109, seen, desktop=desktop)
        train, train_pairs = _judgments(qrels_root / "train.tsv", 919, claims, corpus)
        test, test_pairs = _judgments(qrels_root / "test.tsv", 339, claims, corpus)
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("cannot read retrieval rows") from None
    if corpus.keys() & claims.keys() or train & test or train | test != claims.keys():
        raise ValueError("overlapping or incomplete retrieval split IDs")
    if len(train) < 2 or not test or not corpus:
        raise ValueError("empty retrieval split")
    actual = len(corpus), len(claims), len(train), train_pairs, len(test), test_pairs
    if not fixture and actual != (5183, 1109, 809, 919, 300, 339):
        raise ValueError("unexpected SciFact counts")

    calibration, validation, queries = _claim_ids(train, test, claims, desktop=desktop, fixture=fixture)
    return (
        _split("calibration", calibration, claims),
        _split("validation", validation, claims),
        _split("queries", queries, claims),
        _split("corpus", sorted(corpus), corpus),
    )
