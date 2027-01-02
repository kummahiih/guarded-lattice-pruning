"""Fresh Linux CPU stock reload of a pinned save_bert export. Run with python -I."""

from base64 import b64encode
from contextlib import redirect_stderr, redirect_stdout
from hashlib import file_digest
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter


class _Rejected(ValueError):
    """Fixed diagnostic safe to send to the caller."""


def _check(root, request):
    limits = {"config.json": 65536, "model.safetensors": 96 << 20}
    if (not root.is_absolute() or root.is_symlink() or not root.is_dir()
            or {p.name for p in root.iterdir()} != limits.keys()
            or request["pins"].keys() != limits.keys()):
        raise _Rejected("expected exactly two pinned export files")
    for name, limit in limits.items():
        path = root / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
            raise _Rejected("invalid export file")
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != request["pins"][name]:
                raise _Rejected("export digest mismatch")

    raw = (root / "config.json").read_bytes()
    config = json.loads(raw)
    width = config["intermediate_size"]
    sizes = dict(vocab_size=30522, hidden_size=384, intermediate_size=width,
                 num_hidden_layers=6, num_attention_heads=12,
                 max_position_embeddings=512, type_vocab_size=2)
    if width in (6, 8, 12):
        sizes.update(vocab_size=37, hidden_size=8, num_hidden_layers=2,
                     num_attention_heads=2, max_position_embeddings=32)
    elif width not in (1536, 1384, 1232, 1072, 920, 768, 616, 384):
        raise _Rejected("unexpected MiniLM export width")
    expected = dict(model_type="bert", architectures=["BertModel"], **sizes)
    if type(width) is not int or raw != json.dumps(expected, sort_keys=True).encode():
        raise _Rejected("expected a canonical save_bert configuration")
    length = request["length"]
    sequences = request.get("sequences", [])
    if (type(request["time"]) is not bool or type(length) is not int
            or not 0 < length <= min(256, sizes["max_position_embeddings"])
            or not isinstance(sequences, list) or len(sequences) > 6000):
        raise _Rejected("invalid encoding request")
    for ids in (request["example"], *sequences):
        if (not isinstance(ids, list) or not 0 < len(ids) <= length
                or any(type(i) is not int or not 0 < i < sizes["vocab_size"] for i in ids)):
            raise _Rejected("invalid token sequence")
    return sizes


def _encoding_rows(rows, progress):
    """Report only completed counts and elapsed time, after the timing loop."""
    if progress is None or len(rows) < 2:
        yield from rows
        return
    start = last = perf_counter()
    print(f"  Encoding {len(rows)} sequences", file=progress, flush=True)
    for done, ids in enumerate(rows, 1):
        yield ids
        now = perf_counter()
        if now - last >= 15 or done == len(rows):
            print(f"  Encoded {done}/{len(rows)} sequences in {now - start:.1f} s",
                  file=progress, flush=True)
            last = now


def _measure(root, request, sizes, progress):
    import numpy as np
    import torch
    from safetensors import safe_open
    from transformers import BertConfig, BertModel

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as weights:
        # Construct only the shape schema before the real allocation.
        with torch.device("meta"):
            schema = BertModel(BertConfig(**sizes, attn_implementation="eager")).state_dict()
        if set(weights.keys()) != schema.keys():
            raise _Rejected("unexpected export keys")
        for key, tensor in schema.items():
            view = weights.get_slice(key)
            if view.get_shape() != list(tensor.shape) or view.get_dtype() != "F32":
                raise _Rejected("unexpected export shape or dtype")

        start = perf_counter()
        model, info = BertModel.from_pretrained(
            str(root), local_files_only=True, use_safetensors=True, trust_remote_code=False,
            token=False, use_kernels=False, attn_implementation="eager", output_loading_info=True,
        )
        model.eval()
        cold = perf_counter() - start
        state = model.state_dict()
        if (type(model) is not BertModel or any(info.values()) or state.keys() != schema.keys()
                or model.config._attn_implementation != "eager"):
            raise _Rejected("incomplete stock BERT reload")
        for key, tensor in state.items():
            if (tensor.device.type != "cpu" or tensor.dtype != torch.float32
                    or not torch.isfinite(tensor).all()
                    or not torch.equal(tensor, weights.get_tensor(key))):
                raise _Rejected("stock reload changed a parameter")

    def batch(ids):
        tokens = torch.tensor([ids + [0] * (request["length"] - len(ids))])
        mask = tokens.ne(0).long()
        return tokens, mask, mask.numpy().astype(bool)

    def encode(tokens, mask, valid):
        states = model(input_ids=tokens, attention_mask=mask).last_hidden_state.numpy()
        pooled = states[valid].mean(axis=0)
        norm = np.linalg.norm(pooled)
        if not np.isfinite(states).all() or not np.isfinite(norm) or norm == 0:
            raise _Rejected("invalid validation embedding")
        return pooled / norm

    example = batch(request["example"])
    latencies = []
    with torch.no_grad():
        if request["time"]:
            for _ in range(20):
                encode(*example)
            for _ in range(100):
                start = perf_counter()
                vector = encode(*example)
                latencies.append(perf_counter() - start)
        else:
            vector = encode(*example)
        result = dict(embedding=vector.tolist(), parameters=sum(p.numel() for p in model.parameters()),
                      cold_seconds=cold, latencies=latencies)
        if "sequences" in request:
            # One row at a time, retaining only the compact pooled vectors.
            rows = request["sequences"]
            vectors = np.empty((len(rows), sizes["hidden_size"]), dtype="<f4")
            for i, ids in enumerate(_encoding_rows(rows, progress)):
                vectors[i] = encode(*batch(ids))
            result["vectors_b64"] = b64encode(vectors.tobytes()).decode("ascii")
    result["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return result


def main():
    attempts = []

    def offline(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            attempts.append(event)
            raise _Rejected("network operation during stock reload")

    sys.addaudithook(offline)
    home = os.environ["HOME"]
    os.environ.clear()
    os.environ.update(HOME=home, HF_HOME=str(Path(home) / "hub"), HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_UPDATE_CHECK="1",
                      USE_HUB_KERNELS="0", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    raw = sys.stdin.buffer.read((12 << 20) + 1)
    if len(raw) > 12 << 20:
        raise _Rejected("oversized encoding request")
    root, request = Path(sys.argv[1]), json.loads(raw)
    del raw
    # Keep stdout exclusively for the JSON response and suppress library logs.
    progress = sys.stderr if request.get("time") else None
    with open(os.devnull, "w") as sink, redirect_stderr(sink), redirect_stdout(sink):
        result = _measure(root, request, _check(root, request), progress)
    if attempts or "guarded_lattice_pruning" in sys.modules:
        raise _Rejected("expected isolated offline stock reload")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except _Rejected as exc:
        sys.exit(str(exc))
    except Exception as exc:
        sys.exit(f"stock reload failed ({type(exc).__name__})")
