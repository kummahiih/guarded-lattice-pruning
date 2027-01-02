"""Synthetic MiniLM inputs with independent tensor shapes and local test pins."""

from hashlib import sha256
import json
from math import prod
from pathlib import Path
from struct import pack as struct_pack
from tempfile import mkdtemp

from guarded_lattice_pruning.minilm_preflight import Staging


def pack(header, payload: bytes) -> bytes:
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw + payload


def model_files() -> dict[str, bytes]:
    config = dict(
        model_type="bert", architectures=["BertModel"], vocab_size=108, hidden_size=8,
        intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        max_position_embeddings=256, type_vocab_size=2,
    )
    vocab = ["[PAD]"] + [f"[unused{i}]" for i in range(99)]
    vocab += ["[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "cat", "dog", "##s"]

    positions = struct_pack("<256q", *range(256))
    header = {
        "__metadata__": {"format": "pt"},
        "embeddings.position_ids": dict(dtype="I64", shape=[1, 256], data_offsets=[0, len(positions)]),
    }
    shapes = {
        "embeddings.word_embeddings.weight": (108, 8),
        "embeddings.position_embeddings.weight": (256, 8),
        "embeddings.token_type_embeddings.weight": (2, 8),
        "embeddings.LayerNorm.weight": (8,),
        "embeddings.LayerNorm.bias": (8,),
        "pooler.dense.weight": (8, 8),
        "pooler.dense.bias": (8,),
    }
    for i in range(2):
        prefix = f"encoder.layer.{i}."
        for name in ("attention.self.query", "attention.self.key", "attention.self.value",
                     "attention.output.dense", "intermediate.dense", "output.dense"):
            shape = {"intermediate.dense": (32, 8), "output.dense": (8, 32)}.get(name, (8, 8))
            shapes[prefix + name + ".weight"] = shape
            shapes[prefix + name + ".bias"] = (shape[0],)
        for norm in ("attention.output.LayerNorm", "output.LayerNorm"):
            shapes[prefix + norm + ".weight"] = (8,)
            shapes[prefix + norm + ".bias"] = (8,)

    offset = len(positions)
    for name, shape in shapes.items():
        end = offset + 4 * prod(shape)
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[offset, end])
        offset = end
    return {
        "config.json": json.dumps(config).encode(),
        "vocab.txt": ("\n".join(vocab) + "\n").encode(),
        "model.safetensors": pack(header, positions + bytes(offset - len(positions))),
    }


def stage(base: Path, source: str, files: dict[str, bytes], *,
          license_review="fixture-review") -> Staging:
    parent = Path(mkdtemp(dir=base))
    root = parent / "snapshot"
    root.mkdir()
    roles = {
        "config.json": "config", "model.safetensors": "weights", "vocab.txt": "tokenizer",
        "corpus.jsonl": "corpus", "queries.jsonl": "queries",
        "train.tsv": "qrels", "test.tsv": "qrels",
    }
    entries = []
    for name, data in files.items():
        (root / name).write_bytes(data)
        entries.append(dict(path=name, role=roles.get(name, "tokenizer"), size_bytes=len(data),
                            sha256=sha256(data).hexdigest()))
    model = source == "fixture/minilm"
    record = dict(
        kind="model" if model else "dataset", source=source, revision="a" * 40,
        license="Apache-2.0" if model else "CC-BY-SA-4.0", license_review=license_review,
        limits=dict(max_files=8, max_file_bytes=1 << 20, max_total_bytes=2 << 20),
        files=entries,
    )
    raw = json.dumps(record).encode()
    manifest = parent / "manifest.json"
    manifest.write_bytes(raw)
    return Staging(root, manifest, sha256(raw).hexdigest())
