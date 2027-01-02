"""Read-only input checks for the fixed, offline MiniLM retrieval pilot.

No acquisition, tensor loading or approval. Keep the staging trees immutable
through use. Supply the manifest pins and rights references independently.
"""

from datetime import date
from hashlib import sha1
import json
from math import prod
from pathlib import Path
from struct import pack
from typing import NamedTuple

from ._fp64_plan import check_workspace
from ._minilm_data import Split, check_splits
from .artifact_manifest import _integer, _unique_keys, verify_artifact_manifest
from .evaluation import BudgetPlan, matched_budgets
from .framework_profile import _RUNTIME, check_local_bert, check_profile


MODEL = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
DATA = ("BeIR/scifact", "b3b5335604bf5ee3c4447671af975ea25143d4f5")
QRELS = ("BeIR/scifact-qrels", "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029")
# A second comparison after GLP-16 verification, never an input approval.
_PUBLISHED_WEIGHTS = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
_POSITION_IDS = "embeddings.position_ids"
_MAX_RSS = 6 << 30


class Staging(NamedTuple):
    root: Path
    manifest: Path
    trusted_sha256: str


class _Architecture(NamedTuple):
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    max_position_embeddings: int
    type_vocab_size: int


_MINILM = _Architecture(30522, 384, 1536, 6, 12, 512, 2)
_TINY = _Architecture(108, 8, 32, 2, 2, 256, 2)


class Measurement(NamedTuple):
    device: str = "cpu"
    dtype: str = "float32"
    threads: int = 1
    batch_size: int = 1
    sequence_length: int = 256
    pooling: str = "masked_mean"
    normalization: str = "l2"
    exclude_padding: bool = True
    warmups: int = 20
    repetitions: int = 100
    processes: int = 5
    order_seed: int = 2402
    timeout_seconds: int = 900


class TrialPlan(NamedTuple):
    """Every arm shares every budget and one measurement policy."""

    budgets: BudgetPlan
    arms: tuple[str, ...]
    measurement: Measurement
    original_parameters: int
    reduced_parameters: tuple[int, ...]
    workspace_bytes: int
    estimated_bytes: int
    window_size: int = 7
    damping: float = 1e-4


class Preflight(NamedTuple):
    plan: TrialPlan
    splits: tuple[Split, ...]
    manifest_pins: tuple[str, ...]
    holds: tuple[str, ...]


def _shapes(arch):
    v, h, d, layers, _, positions, types = arch
    result = {
        "embeddings.word_embeddings.weight": [v, h],
        "embeddings.position_embeddings.weight": [positions, h],
        "embeddings.token_type_embeddings.weight": [types, h],
        "embeddings.LayerNorm.weight": [h],
        "embeddings.LayerNorm.bias": [h],
        "pooler.dense.weight": [h, h],
        "pooler.dense.bias": [h],
    }
    for i in range(layers):
        prefix = f"encoder.layer.{i}."
        for projection, shape in (
            ("attention.self.query", [h, h]), ("attention.self.key", [h, h]),
            ("attention.self.value", [h, h]), ("attention.output.dense", [h, h]),
            ("attention.output.LayerNorm", [h]), ("intermediate.dense", [d, h]),
            ("output.dense", [h, d]), ("output.LayerNorm", [h]),
        ):
            result[prefix + projection + ".weight"] = shape
            result[prefix + projection + ".bias"] = shape[:1]
    return result


def _plan(arch, memory_cap):
    if type(memory_cap) is not int or memory_cap <= 0:
        raise ValueError("expected a positive byte cap")
    h, d = arch.hidden_size, arch.intermediate_size
    budgets = matched_budgets(d)
    if len(budgets.rows) < 3:
        raise ValueError("need three distinct reduced widths")
    parameters = sum(prod(shape) for shape in _shapes(arch).values())
    reduced = tuple(parameters - arch.num_hidden_layers * (2 * h + 1) * (d - row.retained_width)
                    for row in budgets.rows)
    # Reserve both orders and the FP32 export path, one FFN site at a time.
    workspace = check_workspace(
        (h, d), tuple((i,) for i in range(d)), 1 << 30, distinct=3,
        budgets=budgets.deleted_groups(1),
    )
    measurement = Measurement()
    n = measurement.sequence_length
    scratch = 4 * (4 * arch.num_attention_heads * n * n + 16 * n * h + 4 * n * d)
    retrieval = 4 * (5183 + 300) * h
    # Framework reserve, three model-sized payloads, workspace and bounded buffers.
    estimate = (2 << 30) + 3 * (4 * parameters + 8 * arch.max_position_embeddings)
    estimate += workspace + scratch + retrieval
    if estimate > min(memory_cap, _MAX_RSS):
        raise MemoryError("estimated CPU working set exceeds cap")
    arms = ("static", "windows", "windows_segment", "windows_two_pass",
            "reversal", "reversal_segment", "reversal_two_pass")
    return TrialPlan(budgets, arms, measurement, parameters, reduced, workspace, estimate)


def trial_plan(*, memory_cap=_MAX_RSS) -> TrialPlan:
    """Return planning estimates for the full MiniLM target without any inputs."""
    return _plan(_MINILM, memory_cap)


def _layout(header, arch, payload_bytes):
    expected = _shapes(arch)
    expected[_POSITION_IDS] = [1, arch.max_position_embeddings]
    if not isinstance(header, dict) or header.get("__metadata__", {"format": "pt"}) != {"format": "pt"}:
        raise ValueError("unexpected Safetensors metadata")
    if header.keys() - {"__metadata__"} != expected.keys():
        raise ValueError("unexpected or missing MiniLM tensor keys")

    spans = []
    for key, shape in expected.items():
        entry = header[key]
        if not isinstance(entry, dict) or entry.keys() != {"shape", "dtype", "data_offsets"}:
            raise ValueError("invalid tensor descriptor")
        dtype, size = ("I64", 8) if key == _POSITION_IDS else ("F32", 4)
        if entry["dtype"] != dtype:
            raise ValueError("unexpected tensor dtype")
        if entry["shape"] != shape or any(type(n) is not int for n in entry["shape"]):
            raise ValueError("unexpected tensor shape")
        offsets = entry["data_offsets"]
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(x) is not int for x in offsets)):
            raise ValueError("invalid tensor offsets")
        start, end = offsets
        # The product uses only known dimensions, never untrusted values.
        if not 0 <= start < end <= payload_bytes or end - start != size * prod(shape):
            raise ValueError("tensor offsets exceed payload or disagree with shape")
        spans.append((start, end))
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError("gap or overlap in tensor offsets")
        cursor = end
    if cursor != payload_bytes:
        raise ValueError("unclaimed tensor payload")
    return header[_POSITION_IDS]["data_offsets"][0]


def _check_weights(path, length, arch):
    with path.open("rb") as stream:
        n = int.from_bytes(stream.read(8), "little")
        if not 2 <= n <= min(length - 8, 64 << 10) or n % 8:
            raise ValueError("invalid MiniLM header length")
        raw = stream.read(n)
        if not raw.startswith(b"{") or not raw.rstrip(b" ").endswith(b"}"):
            raise ValueError("invalid MiniLM header padding")
        try:
            header = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys,
                                parse_int=_integer, parse_float=_integer, parse_constant=_integer)
        except (ValueError, RecursionError):
            raise ValueError("invalid MiniLM header JSON") from None
        offset = _layout(header, arch, length - 8 - n)
        # Older BERT checkpoints persisted this one deterministic buffer.
        stream.seek(8 + n + offset)
        count = arch.max_position_embeddings
        if stream.read(8 * count) != pack(f"<{count}q", *range(count)):
            raise ValueError("unexpected BERT position IDs")


def _check_model(root, snapshot, arch):
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if config != dict(arch._asdict(), model_type="bert", architectures=["BertModel"]):
        raise ValueError("config differs from the frozen BERT architecture")
    special = {0: "[PAD]", 100: "[UNK]", 101: "[CLS]", 102: "[SEP]", 103: "[MASK]"}
    with (root / "vocab.txt").open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            word = line.rstrip("\n")
            if (len(word) > 256 or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in word)
                    or (index in special and word != special[index])):
                raise ValueError("invalid WordPiece token or special ID")
    files = {f.role: f for f in snapshot.files}
    weights = files["weights"]
    if arch == _MINILM:
        if (weights.size_bytes != 90868376 or weights.sha256 != _PUBLISHED_WEIGHTS
                or files["tokenizer"].size_bytes != 231508):
            raise ValueError("files disagree with MiniLM registry metadata")
        # Compare Git object identity in addition to the manifest's SHA-256 pin.
        blob = b"blob 231508\0" + (root / "vocab.txt").read_bytes()
        if sha1(blob, usedforsecurity=False).hexdigest() != "fb140275c155a9c7c5a3b3e0e77a9e839594a938":
            raise ValueError("unexpected MiniLM vocabulary revision")
    _check_weights(root / weights.path, weights.size_bytes, arch)


def preflight(model: Staging, data: Staging, qrels: Staging, *, rights: dict[str, str],
              profile: dict, observed: dict, as_of: date, memory_cap=_MAX_RSS,
              fixture=False) -> Preflight:
    """Check independent pins, rights references, CPU evidence and split isolation.

    The caller authenticates the records, including the mapping from repository
    name to rights-review reference. A synthetic fixture reports profile holds
    but cannot clear them or be used as evidence for a pretrained run.
    """
    if type(fixture) is not bool:
        raise TypeError("fixture must be boolean")
    arch = _TINY if fixture else _MINILM
    plan = _plan(arch, memory_cap)
    review = check_profile(profile, observed, as_of=as_of)
    if review.holds and not fixture:
        raise ValueError("GLP-22 framework review on hold")

    identities = (MODEL, DATA, QRELS)
    if fixture:
        identities = tuple(("fixture/" + name, "a" * 40)
                           for name in ("minilm", "scifact", "scifact-qrels"))
    if not isinstance(rights, dict) or rights.keys() != {name for name, _ in identities}:
        raise ValueError("missing model, retrieval or judgment rights review")

    bert = check_local_bert(dict(_RUNTIME, tokenizer_class="BertTokenizer"),
                            model.root, model.manifest, trusted_sha256=model.trusted_sha256)
    records, labels = (
        verify_artifact_manifest(s.root, s.manifest, kind="dataset", trusted_sha256=s.trusted_sha256)
        for s in (data, qrels)
    )
    snapshots = bert, records, labels
    for snapshot, identity in zip(snapshots, identities, strict=True):
        if (snapshot.source, snapshot.revision) != identity:
            raise ValueError("unexpected source or immutable revision")
        license_id = "Apache-2.0" if snapshot.kind == "model" else "CC-BY-SA-4.0"
        if snapshot.license != license_id or rights[snapshot.source] != snapshot.license_review:
            raise ValueError("license or rights review mismatch")
    if records.total_bytes + labels.total_bytes > 128 << 20:
        raise ValueError("retrieval inputs exceed pilot cap")

    _check_model(Path(model.root), bert, arch)
    splits = check_splits(Path(data.root), records, Path(qrels.root), labels, fixture=fixture)
    holds = review.holds + (("synthetic fixture only",) if fixture else ())
    return Preflight(plan, splits, tuple(s.manifest_sha256 for s in snapshots), holds)
