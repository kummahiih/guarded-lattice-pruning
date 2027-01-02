"""Read-only Ajax metadata inspection for generated, immutable staging trees.

A pinned manifest binds the four JSON documents and declares the expected
payloads. Use verify_ajax_shards to authenticate their bytes and layout.
"""

from fractions import Fraction
from hashlib import sha256
from math import prod
from pathlib import Path
import re
from typing import NamedTuple

from .artifact_manifest import (
    ArtifactFile, ArtifactLimits, _check_inventory, _check_type, _fields,
    _manifest_entries, _parse_json, _read_manifest,
)


# One snapshot includes the required adapter. Accept no arbitrary subpaths.
_JSON = {
    "config": ("config.json", 64 << 10),
    "index": ("model.safetensors.index.json", 1 << 20),
    "adapter_config": ("ajax-adapter/adapter_config.json", 64 << 10),
    "tensors": ("tensors.json", 2 << 20),
}
_ADAPTER = "ajax-adapter/adapter_model.safetensors"
_LIMITS = ArtifactLimits(64 + len(_JSON) + 1, 8 << 30, 32 << 30)
_TEXT = "model.language_model.layers."
_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_BYTES = {"BF16": 2, "F16": 2, "F32": 4}


class Tensor(NamedTuple):
    name: str
    shard: str
    dtype: str
    shape: tuple[int, ...]
    component: str
    block_id: int | None


class LoRA(NamedTuple):
    target: Tensor
    a: Tensor
    b: Tensor
    rank: int
    alpha: int

    @property
    def scale(self):
        return Fraction(self.alpha, self.rank)


class TextBlock(NamedTuple):
    block_id: int
    gate: Tensor
    up: Tensor
    down: Tensor
    adapters: tuple[LoRA, ...]


class AjaxInventory(NamedTuple):
    """Check holds to distinguish metadata inspection from verified shards."""

    source: str
    revision: str
    license: str
    license_review: str
    manifest_sha256: str
    files: tuple[ArtifactFile, ...]
    hidden_size: int
    intermediate_size: int
    blocks: tuple[TextBlock, ...]
    tensors: tuple[Tensor, ...]
    adapters: tuple[LoRA, ...]
    holds: tuple[str, ...] = ("payload hashes unverified", "no real loading approval")


def _metadata(root, files):
    count = sum(f.role == "weights" for f in files)
    if not 1 <= count <= 64:
        raise ValueError("expected 1 to 64 backbone shards")
    expected = {path: (role, cap) for role, (path, cap) in _JSON.items()}
    expected[_ADAPTER] = ("adapter_weights", 1 << 30)
    for i in range(1, count + 1):
        name = f"model-{i:05d}-of-{count:05d}.safetensors"
        expected[name] = ("weights", _LIMITS.max_file_bytes)
    for file in files:
        if file.path not in expected or file.role != expected[file.path][0]:
            raise ValueError("unexpected Ajax path or role")
        if not 0 < file.size_bytes <= expected.pop(file.path)[1]:
            raise ValueError("invalid Ajax file size or role cap exceeded")
    if expected:
        raise ValueError(f"missing required Ajax file: {min(expected)}")

    _check_inventory(root, files)
    documents = {}
    for file in files:
        path = root / file.path
        if _check_type(path) != file.size_bytes:
            raise ValueError(f"length mismatch: {file.path}")
        if file.role in _JSON:
            with path.open("rb") as stream:
                raw = stream.read(file.size_bytes + 1)
            if len(raw) != file.size_bytes or sha256(raw).hexdigest() != file.sha256:
                raise ValueError(f"metadata length or SHA-256 mismatch: {file.path}")
            documents[file.role] = _parse_json(raw)
    return documents


def _positive(value, cap):
    if type(value) is not int or not 1 <= value <= cap:
        raise ValueError(f"expected a positive integer no greater than {cap}")
    return value


def _dimensions(config):
    _fields(config, ("model_type", "architectures", "text_config"))
    if (config["model_type"] != "qwen3_5"
            or config["architectures"] != ["Qwen3_5ForConditionalGeneration"]):
        raise ValueError("unsupported Ajax architecture")
    text = config["text_config"]
    _fields(text, ("num_hidden_layers", "hidden_size", "intermediate_size", "hidden_act"))
    if text["hidden_act"] != "silu":
        raise ValueError("expected SiLU gating")
    return (_positive(text["num_hidden_layers"], 128), _positive(text["hidden_size"], 16384),
            _positive(text["intermediate_size"], 65536))


def _component(name, shape, layers, hidden):
    # Match the entire text namespace so auxiliary MLPs never become text blocks.
    if ".lora_" in name:
        raise ValueError("adapter factor in backbone shard")
    if name.startswith(_TEXT):
        index, _, suffix = name[len(_TEXT):].partition(".")
        if not re.fullmatch(r"0|[1-9][0-9]{0,2}", index) or int(index) >= layers:
            raise ValueError("invalid text block ID")
        if suffix in (f"mlp.{p}.weight" for p in _PROJECTIONS):
            return "backbone", int(index)
        if re.fullmatch(r"self_attn\.[qkvo]_proj\.weight", suffix):
            axis = 0 if suffix == "self_attn.o_proj.weight" else 1
            if len(shape) != 2 or shape[axis] != hidden:
                raise ValueError("attention projection disagrees with hidden width")
            return "backbone", int(index)
        if suffix in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            if shape != (hidden,):
                raise ValueError("normalization disagrees with hidden width")
            return "backbone", int(index)
    if name in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        if len(shape) != 2 or shape[1] != hidden:
            raise ValueError("vocabulary matrix disagrees with hidden width")
        return "backbone", None
    if name == "model.language_model.norm.weight" and shape == (hidden,):
        return "backbone", None
    for prefix, component in (("model.visual.", "vision"), ("router.", "router"), ("mtp.", "mtp")):
        if name.startswith(prefix) and name.endswith(".weight"):
            return component, None
    raise ValueError("unrecognized backbone tensor")


def _tensors(descriptions, index, files, layers, hidden):
    _fields(index, ("weight_map",))
    weight_map = index["weight_map"]
    if not isinstance(weight_map, dict) or not 1 <= len(weight_map) <= 8192:
        raise ValueError("invalid backbone index")
    if not isinstance(descriptions, dict) or not 1 <= len(descriptions) <= 8192:
        raise ValueError("invalid tensor inventory")
    # Account for the 8-byte length field. Actual headers and offsets are
    # unavailable here, so only check that the declared data could fit.
    remaining = {
        f.path: f.size_bytes - 8 for f in files if f.role in ("weights", "adapter_weights")
    }
    tensors = {}
    backbone = {}
    for name in sorted(descriptions):
        if len(name) > 256 or not re.fullmatch(r"[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)*", name):
            raise ValueError("invalid tensor name")
        entry = descriptions[name]
        _fields(entry, ("shard", "dtype", "shape"))
        shard, dtype, shape = entry["shard"], entry["dtype"], entry["shape"]
        if not isinstance(shard, str) or shard not in remaining:
            raise ValueError("invalid tensor shard")
        if not isinstance(dtype, str) or dtype not in _BYTES:
            raise ValueError("unsupported tensor dtype")
        if not isinstance(shape, list) or not 1 <= len(shape) <= 4:
            raise ValueError("invalid tensor shape")
        shape = tuple(_positive(n, 262144) for n in shape)
        remaining[shard] -= prod(shape) * _BYTES[dtype]
        if remaining[shard] <= 0:
            raise ValueError("described tensors exceed shard capacity")
        if shard == _ADAPTER:
            component, block_id = "adapter", None
        else:
            component, block_id = _component(name, shape, layers, hidden)
            backbone[name] = shard
        tensors[name] = Tensor(name, shard, dtype, shape, component, block_id)
    if backbone != weight_map or set(backbone.values()) != remaining.keys() - {_ADAPTER}:
        raise ValueError("backbone index and declared shards disagree")
    if any(n > 8 << 20 for n in remaining.values()):
        raise ValueError("implied tensor header exceeds 8 MiB")
    return tensors


def _adapters(config, manifest, tensors):
    if not isinstance(config, dict):
        raise ValueError("expected an adapter configuration")
    config = config.copy()
    ranks = config.pop("rank_pattern", {})
    alphas = config.pop("alpha_pattern", {})
    _fields(config, ("peft_type", "base_model_name_or_path", "revision", "r",
                     "lora_alpha", "target_modules", "fan_in_fan_out"))
    if config["peft_type"] != "LORA" or config["fan_in_fan_out"] is not False:
        raise ValueError("expected linear LoRA in output-by-input orientation")
    if (config["base_model_name_or_path"], config["revision"]) != (
            manifest["source"], manifest["revision"]):
        raise ValueError("adapter base identity mismatch")
    default_rank = _positive(config["r"], 1024)
    default_alpha = _positive(config["lora_alpha"], 65536)
    targets = config["target_modules"]
    if (not isinstance(targets, list) or not 1 <= len(targets) <= 1024
            or not all(isinstance(t, str) for t in targets) or len(set(targets)) != len(targets)):
        raise ValueError("expected distinct, explicit adapter targets")
    # Accept only exact module keys. Never interpret a pattern as a regex
    # or suffix that could silently affect another projection.
    for overrides in (ranks, alphas):
        if not isinstance(overrides, dict) or overrides.keys() - set(targets):
            raise ValueError("LoRA overrides must name explicit targets")
    factors = {n: t for n, t in tensors.items() if t.component == "adapter"}
    updates = []
    for module in sorted(targets):
        rank = _positive(ranks.get(module, default_rank), 1024)
        alpha = _positive(alphas.get(module, default_alpha), 65536)
        target = tensors.get(module + ".weight")
        if (target is None or target.component == "adapter" or len(target.shape) != 2
                or module == "model.language_model.embed_tokens"):
            raise ValueError("adapter target must name an existing linear projection")
        output, inputs = target.shape
        prefix = f"base_model.model.{module}.lora_"
        a = factors.pop(prefix + "A.weight", None)
        b = factors.pop(prefix + "B.weight", None)
        if a is None or b is None:
            raise ValueError("missing required adapter factors")
        if a.shape != (rank, inputs) or b.shape != (output, rank) or a.dtype != b.dtype:
            raise ValueError("incompatible LoRA factors")
        updates.append(LoRA(target, a, b, rank, alpha))
    if factors:
        raise ValueError("unexpected adapter factors")
    return tuple(updates)


def _block(i, hidden, expansion, tensors, updates):
    projections = []
    for name in _PROJECTIONS:
        key = f"{_TEXT}{i}.mlp.{name}.weight"
        tensor = tensors.get(key)
        shape = (hidden, expansion) if name == "down_proj" else (expansion, hidden)
        if tensor is None or tensor.shape != shape:
            raise ValueError(f"missing projection or wrong shape: {key}")
        projections.append(tensor)
    return TextBlock(i, *projections, tuple(u for u in updates if u.target.block_id == i))


def inspect_ajax_inventory(
    root: str | Path, manifest_path: str | Path, *, trusted_sha256: str,
) -> AjaxInventory:
    """Check a generated snapshot against a separately authenticated manifest.

    Keep both inputs immutable under trusted parents. Reject malformed or
    inconsistent metadata with ValueError. Never open a weight file.
    """
    root = Path(root)
    try:
        raw = _read_manifest(root, Path(manifest_path), trusted_sha256)
        manifest = _parse_json(raw, max_digits=11)
        _, files = _manifest_entries(manifest, "ajax", _LIMITS)
        docs = _metadata(root, files)
    except OSError as error:
        raise ValueError("cannot read local Ajax inventory") from error

    layers, hidden, expansion = _dimensions(docs["config"])
    tensors = _tensors(docs["tensors"], docs["index"], files, layers, hidden)
    updates = _adapters(docs["adapter_config"], manifest, tensors)
    blocks = tuple(_block(i, hidden, expansion, tensors, updates) for i in range(layers))
    return AjaxInventory(
        manifest["source"], manifest["revision"], manifest["license"], manifest["license_review"],
        trusted_sha256, files, hidden, expansion, blocks, tuple(tensors.values()), updates,
    )
