"""Offline evidence and local input checks for stock CPU BERT.

No optional imports, package discovery, process configuration or model loading.
Review and observation records must come from independent trusted sources.
"""

from datetime import date
import json
from pathlib import Path

from . import profile_review
from .artifact_manifest import VerifiedSnapshot, _unique_keys, verify_artifact_manifest


# Mandatory edges for the selected Linux builds. Keep them independent of the
# submitted dependency lists so dropping an entire subtree still leaves a hold.
_REQUIRED = {
    "torch": ("cpu-math", "openmp", "libstdc++", "filelock", "typing-extensions",
              "setuptools", "sympy", "networkx", "jinja2", "fsspec"),
    "transformers": ("huggingface-hub", "numpy", "packaging", "pyyaml", "regex",
                     "tokenizers", "typer", "safetensors", "tqdm", "kernels"),
    "huggingface-hub": ("click", "filelock", "fsspec", "hf-xet", "httpx2", "packaging",
                        "pyyaml", "tqdm", "typing-extensions"),
    "kernels": ("huggingface-hub", "packaging", "pyyaml", "tomlkit"),
    "tokenizers": ("huggingface-hub",),
    "httpx2": ("httpcore2", "anyio", "truststore", "idna", "typing-extensions"),
    "httpcore2": ("truststore", "h11"),
    "anyio": ("idna", "typing-extensions"),
    "typer": ("pydantic", "shellingham", "rich", "annotated-doc", "typing-extensions"),
    "pydantic": ("typing-extensions", "annotated-types", "pydantic-core", "typing-inspection"),
    "pydantic-core": ("typing-extensions",),
    "typing-inspection": ("typing-extensions",),
    "rich": ("pygments", "markdown-it-py"),
    "markdown-it-py": ("mdurl",),
    "sympy": ("mpmath",),
    "jinja2": ("markupsafe",),
}
_ABI3 = "cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64"
_LINUX = "manylinux2014_x86_64.manylinux_2_17_x86_64"
_TAGS = {
    "torch": "cp312-cp312-manylinux_2_28_x86_64",
    "transformers": "py3-none-any",
    "huggingface-hub": "py3-none-any",
    "safetensors": _ABI3,
    "tokenizers": _ABI3,
    "kernels": f"cp312-cp312-{_LINUX}",
    "hf-xet": f"cp38-abi3-{_LINUX}",
}
_NATIVE = {
    "python", "numpy", "glibc", "libstdc++", "libgcc", "zlib", "libgfortran", "libquadmath", "openblas",
    "torch", "cpu-math", "openmp", "safetensors", "tokenizers", "kernels", "hf-xet",
    "pyyaml", "regex", "pydantic-core", "markupsafe",
}
_IDENTITY = ("filename", "version", "sha256", "native", "requires")


def _framework_holds(profile, items, observed):
    if (profile.get("abi") != "cp312" or
            profile.get("platform") != "manylinux_2_27_x86_64.manylinux_2_28_x86_64"):
        yield "expected CPython 3.12 on Linux x86-64"
    for name in observed:
        if name not in items:
            yield f"undeclared artifact {name}"
    for name, item in items.items():
        if not isinstance(item, dict) or not isinstance(name, str):
            continue  # GLP-18 already reports malformed entries.
        normalized = name.lower().replace("_", "-")
        if normalized.startswith(("cuda", "nvidia-", "rocm", "triton")):
            yield f"{name}: outside CPU profile"
        if type(item.get("native")) is not bool or (name in _NATIVE and not item["native"]):
            yield f"{name}: missing or incorrect native classification"
        actual = observed.get(name)
        if not isinstance(actual, dict):
            yield f"{name}: missing independent inventory entry"
        elif (type(actual.get("native")) is not bool or
              actual != {key: item.get(key) for key in _IDENTITY}):
            yield f"{name}: unreviewed inventory change"

    for name, tag in _TAGS.items():
        item = items.get(name)
        if not isinstance(item, dict):
            yield f"missing {name}"
            continue
        version = item.get("version")
        if item.get("filename") != f"{name.replace('-', '_')}-{version}-{tag}.whl":
            yield f"{name}: wrong wheel identity or platform"
        if name == "torch" and (item.get("build") != "cpu" or not str(version).endswith("+cpu")):
            yield "expected a CPU-only torch build"
    for name, expected in _REQUIRED.items():
        item = items.get(name)
        if isinstance(item, dict) and isinstance(item.get("requires"), list):
            for dependency in expected:
                if dependency not in item["requires"]:
                    yield f"{name}: missing required edge to {dependency}"


def check_profile(profile: dict, observed: dict, *, as_of: date) -> profile_review.ProfileReview:
    """Compare a frozen review with the separately measured artifact inventory.

    Each observed row contains exactly filename, version, SHA-256, native flag
    and ordered dependency IDs. Include tools and individual native libraries.
    Empty holds indicate consistency only. This does not verify signatures.
    """
    base = profile_review.check_profile(profile, as_of=as_of)
    if not isinstance(observed, dict):
        raise TypeError("expected an independent inventory dictionary")
    items = profile.get("artifacts")
    if not isinstance(items, dict):
        return base
    return base._replace(holds=base.holds + tuple(_framework_holds(profile, items, observed)))


# This is the complete proposed loader policy, not kwargs to pass through.
# A separate launcher must establish and verify the OS controls before import.
_RUNTIME = {
    "device": "cpu", "model_class": "BertModel", "config_class": "BertConfig",
    "attn_implementation": "eager", "local_files_only": True, "use_safetensors": True,
    "trust_remote_code": False, "allow_pickle": False, "use_kernels": False,
    "network": False, "credentials": False, "fresh_cache": True, "read_only": True,
    "environment": {
        "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_XET": "1",
        "HF_HUB_DISABLE_UPDATE_CHECK": "1", "USE_HUB_KERNELS": "0",
    },
}


def _check_config(path):
    # Accept a small data-only constructor input, never arbitrary loader kwargs.
    try:
        config = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    except RecursionError as exc:
        raise ValueError("excessive config nesting") from exc
    sizes = {"vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
             "num_attention_heads", "max_position_embeddings", "type_vocab_size"}
    if (not isinstance(config, dict) or config.get("model_type") != "bert"
            or config.get("architectures") != ["BertModel"]
            or config.keys() - sizes - {"model_type", "architectures"}
            or any(type(config.get(k)) is not int or config[k] <= 0 for k in sizes)):
        raise ValueError("expected a sanitized stock BertModel config")
    return config["vocab_size"]


def _check_framing(path, size):
    # Reject renamed pickle/zip files. GLP-24 separately checks the complete
    # Safetensors header, tensor schema, allocation limits and payload layout.
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 2 <= length <= min(8 << 20, size - 8) or stream.read(1) != b"{":
            raise ValueError("invalid Safetensors framing")


def check_local_bert(
    request: dict, root: str | Path, manifest_path: str | Path, *, trusted_sha256: str,
) -> VerifiedSnapshot:
    """Preflight a declared launch and pinned read-only files without a loader.

    Use a separately authenticated manifest outside the staging tree. Request
    either no tokenizer or BertTokenizer with a pinned local WordPiece vocab.
    A passing input check never overrides a profile hold or authorizes execution.
    """
    if (not isinstance(request, dict) or request.keys() != (_RUNTIME.keys() | {"tokenizer_class"})
            or request["tokenizer_class"] not in (None, "BertTokenizer")
            or any(type(request[k]) is not type(v) or request[k] != v
                   for k, v in _RUNTIME.items())):
        raise ValueError("expected the offline stock CPU BERT policy")
    snapshot = verify_artifact_manifest(
        root, manifest_path, kind="model", trusted_sha256=trusted_sha256,
    )
    roles = {"config.json": "config", "model.safetensors": "weights"}
    if request["tokenizer_class"]:
        roles["vocab.txt"] = "tokenizer"
    files = {f.path: f for f in snapshot.files}
    if {path: f.role for path, f in files.items()} != roles:
        raise ValueError("expected exactly the pinned BERT file roles")
    root = Path(root)
    if files["config.json"].size_bytes > 64 << 10:
        raise ValueError("oversized stock BERT config")
    vocab_size = _check_config(root / "config.json")
    _check_framing(root / "model.safetensors", files["model.safetensors"].size_bytes)
    if "vocab.txt" in roles:
        if vocab_size > 65536:
            raise ValueError("oversized WordPiece vocabulary")
        vocab = set()
        with (root / "vocab.txt").open(encoding="utf-8") as stream:
            for line in stream:
                word = line.rstrip("\n")
                if not word or word in vocab or len(vocab) >= vocab_size:
                    raise ValueError("inconsistent WordPiece vocabulary")
                vocab.add(word)
        if len(vocab) != vocab_size:
            raise ValueError("incomplete WordPiece vocabulary")
    return snapshot
