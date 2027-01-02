"""Acquire fixed public MiniLM inputs for a local development run. No model imports."""

import argparse
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from guarded_lattice_pruning._minilm_desktop import cache_root, record, verify
from guarded_lattice_pruning._scifact import prepare_scifact
from guarded_lattice_pruning.minilm_preflight import MODEL, _MINILM, _PUBLISHED_WEIGHTS


class _HubRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        host = url.hostname or ""
        if (url.scheme != "https" or url.username is not None or url.port not in (443, None)
                or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co")))):
            raise ValueError("unexpected Hub redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(repo, name, limit, *, dataset=False):
    source, revision = repo
    prefix = "datasets/" if dataset else ""
    url = f"https://huggingface.co/{prefix}{source}/resolve/{revision}/{name}"
    print(f"Downloading {source} {name}", flush=True)
    opener = build_opener(ProxyHandler({}), _HubRedirect())
    with opener.open(Request(url, headers={"User-Agent": "GLP-25-desktop/1"}), timeout=120) as reply:
        raw = reply.read(limit + 1)
    if not 0 < len(raw) <= limit:
        raise ValueError(f"unexpected download length for {name}")
    return raw


def _model(root, fetch):
    directory = root / "model"
    directory.mkdir()
    sources = {}
    for name, size, expected in (
        ("config.json", 612, "72b987fd805cfa2b58c4c8c952b274a11bfd5a00"),
        ("vocab.txt", 231508, "fb140275c155a9c7c5a3b3e0e77a9e839594a938"),
        ("model.safetensors", 90868376, _PUBLISHED_WEIGHTS),
    ):
        raw = fetch(MODEL, name, size)
        sources[name] = sha256(raw).hexdigest()
        identity = sources[name]
        if name != "model.safetensors":
            identity = sha1(f"blob {size}\0".encode() + raw, usedforsecurity=False).hexdigest()
        if len(raw) != size or identity != expected:
            raise ValueError(f"unexpected MiniLM file at pinned revision: {name}")
        if name == "config.json":
            config = json.loads(raw)
            minimal = dict(_MINILM._asdict(), model_type="bert", architectures=["BertModel"])
            required = dict(minimal, hidden_act="gelu", layer_norm_eps=1e-12, pad_token_id=0,
                            position_embedding_type="absolute")
            if any(config.get(k) != v for k, v in required.items()):
                raise ValueError("source settings disagree with stock BERT")
            raw = json.dumps(minimal, sort_keys=True).encode()
        (directory / name).write_bytes(raw)
    return sources


def prepare(base, dataset, fetch=download):
    target = base / ("scifact" if dataset else "encoder")
    if target.exists():
        verify(target, dataset=dataset)
        print(f"Rechecked {target.name} from the local cache")
        return
    with TemporaryDirectory(dir=base) as temp:
        stage = Path(temp) / "stage"
        stage.mkdir()
        sources = (prepare_scifact if dataset else _model)(stage, fetch)
        record(stage, sources, dataset=dataset)
        for path in stage.rglob("*"):
            if path.is_file():
                path.chmod(0o400)
        stage.rename(target)
    print(f"Prepared {target.name} for desktop development")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scifact", action="store_true",
                        help="also acquire SciFact and judgments for permitted local use")
    args = parser.parse_args()
    os.umask(0o077)
    base = cache_root()
    base.mkdir(parents=True, exist_ok=True)
    prepare(base, False)
    if args.scifact:
        prepare(base, True)


if __name__ == "__main__":
    main()
