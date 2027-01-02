"""Run with python -I in a fresh directory. Only the stock stack may reload."""

from hashlib import sha256
import json
from pathlib import Path
import sys


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        attempts.append(event)
        raise AssertionError(f"unexpected network operation {event}")


attempts = []
sys.addaudithook(offline)
request = json.load(sys.stdin)
root = Path(sys.argv[1])
assert {p.name for p in root.iterdir()} == {"config.json", "model.safetensors"}
for name, digest in request["pins"].items():
    path = root / name
    assert path.is_file() and not path.is_symlink()
    assert sha256(path.read_bytes()).hexdigest() == digest
assert json.loads((root / "config.json").read_bytes()) == request["config"]

import torch
from safetensors import safe_open
from transformers import BertModel

# Inspect the pinned file's layout and expected dimensions before model allocation.
with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as weights:
    assert set(weights.keys()) == set(request["shapes"])
    for key, shape in request["shapes"].items():
        view = weights.get_slice(key)
        assert view.get_shape() == shape and view.get_dtype() == "F32", key

    model, info = BertModel.from_pretrained(
        str(root), local_files_only=True, use_safetensors=True, trust_remote_code=False,
        token=False, use_kernels=False, attn_implementation="eager", output_loading_info=True,
    )
    assert type(model) is BertModel and not any(info.values()), info
    assert model.config._attn_implementation == "eager"
    state = model.state_dict()
    assert set(state) == set(weights.keys())
    for key, tensor in state.items():
        assert tensor.device.type == "cpu" and tensor.dtype == torch.float32
        assert torch.equal(tensor, weights.get_tensor(key)), key

outputs = []
model.eval()
with torch.no_grad():
    for ids, mask in request["examples"]:
        result = model(input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask))
        outputs.append([result.last_hidden_state.tolist(), result.pooler_output.tolist()])
assert "guarded_lattice_pruning" not in sys.modules
assert not attempts, attempts
print(json.dumps(outputs, allow_nan=False))
