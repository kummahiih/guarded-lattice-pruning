"""Narrow a locally constructed stock BERT encoder for CPU evaluation.

The FFN operations need only NumPy. Use the model and export functions inside
the reviewed offline framework environment. No pretrained inputs are loaded.
"""

from collections.abc import Mapping, Set
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .artifact_manifest import ArtifactFile
from .numpy_backend import Fit, calibration_moment, refit
from .reconstruction import _partition


class FFN(NamedTuple):
    """FP32 tensors for the new block, with the original FP64 solve audit."""

    producer_weight: np.ndarray
    producer_bias: np.ndarray
    consumer_weight: np.ndarray
    fit: Fit
    valid_rows: int


def _ordered(values):
    if isinstance(values, (str, bytes, bytearray, Mapping, Set)):
        raise TypeError("expected an ordered sequence of blocks or channel IDs")
    return tuple(values)


def _selection(width, retained):
    ids = _ordered(retained)
    deleted, ordered = _partition(width, ids)
    if not ids or ids != ordered:
        raise ValueError("retain at least one channel in strictly increasing order")
    return ids, deleted


def retained_ids(request, *, blocks, width):
    """Require one common positive width, in original channel order per block."""
    if type(blocks) is not int or type(width) is not int or min(blocks, width) <= 0:
        raise ValueError("expected positive block count and intermediate width")
    result = tuple(_selection(width, row)[0] for row in _ordered(request))
    if len(result) != blocks:
        raise ValueError("expected one retained ID sequence per encoder block")
    if len({len(row) for row in result}) != 1:
        raise ValueError("stock BERT needs one common intermediate width")
    return result


def _valid_tokens(mask, shape):
    if (mask.shape != shape or mask.dtype.kind not in "biu"
            or not np.all((mask == 0) | (mask == 1)) or not mask.any()):
        raise ValueError("expected a matching binary attention mask with valid tokens")
    return mask.astype(bool, copy=False)


def fit_ffn(producer_weight, producer_bias, consumer_weight, activations,
            attention_mask, retained, *, damping=0.0) -> FFN:
    """Refit a single FP32 block on unmasked [batch, token, channel] inputs.

    Supply the input to output.dense, after GELU. The consumer bias stays
    fixed. Any shift of the empirical moment must be requested explicitly.
    """
    if any(x.dtype != np.float32 for x in
           (producer_weight, producer_bias, consumer_weight, activations)):
        raise TypeError("expected FP32 weights, bias and post-activation inputs")
    if producer_weight.ndim != 2:
        raise ValueError("expected a producer weight matrix")
    width, hidden = producer_weight.shape
    if (not hidden or producer_bias.shape != (width,) or consumer_weight.shape != (hidden, width)
            or activations.ndim != 3 or activations.shape[2] != width):
        raise ValueError("inconsistent BERT feed-forward shapes")
    if not np.isfinite(producer_weight).all() or not np.isfinite(producer_bias).all():
        raise ValueError("nonfinite producer")
    ids, deleted = _selection(width, retained)
    valid = _valid_tokens(attention_mask, activations.shape[:2])
    moment = calibration_moment((activations[valid],))
    fit = refit(consumer_weight, moment.raw, deleted, damping=damping)
    with np.errstate(over="ignore"):
        stored = fit.weights.astype(np.float32)
    if not np.isfinite(stored).all():
        raise ValueError("refit cannot be stored in FP32")
    return FFN(producer_weight[list(ids)], producer_bias[list(ids)], stored,
               fit, moment.valid_rows)


_DIMENSIONS = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
               "num_attention_heads", "max_position_embeddings", "type_vocab_size")


def _dimensions(model):
    import torch
    from transformers import BertConfig, BertModel

    if type(model) is not BertModel or type(model.config) is not BertConfig:
        raise TypeError("expected a stock BertModel and BertConfig")
    config = model.config
    if (model.pooler is None or config.is_decoder or config.add_cross_attention
            or config.chunk_size_feed_forward or config._attn_implementation != "eager"
            or config.hidden_act != "gelu" or config.layer_norm_eps != 1e-12
            or config.pad_token_id != 0 or any(m.training for m in model.modules())):
        raise ValueError("expected an unchunked, eager stock BERT encoder in evaluation mode")
    if any(t.device.type != "cpu" or t.dtype != torch.float32 or not torch.isfinite(t).all()
           for t in model.state_dict().values()):
        raise ValueError("expected finite FP32 CPU parameters")
    return {key: getattr(config, key) for key in _DIMENSIONS}


def narrow_bert(model, retained, *, input_ids, attention_mask, damping=0.0):
    """Calibrate all blocks on the original forward pass and build a fresh model.

    Each block may keep different IDs, in ascending order. Only the producer
    rows, producer bias and refitted consumer columns change. The input model
    must use the stock constructor defaults apart from its dimensions.
    """
    import torch
    from transformers import BertConfig, BertModel

    sizes = _dimensions(model)
    ids = retained_ids(retained, blocks=sizes["num_hidden_layers"],
                       width=sizes["intermediate_size"])
    if (input_ids.device.type != "cpu" or attention_mask.device.type != "cpu"
            or input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("expected CPU token IDs and attention mask")
    mask = attention_mask.detach().numpy()
    _valid_tokens(mask, tuple(input_ids.shape))

    # Rebind dictionary entries only. Never write into a source tensor.
    state = model.state_dict()
    fitted = set()

    def capture(i):
        prefix = f"encoder.layer.{i}."
        keys = [prefix + suffix for suffix in
                ("intermediate.dense.weight", "intermediate.dense.bias", "output.dense.weight")]

        def before_consumer(module, args):
            if i in fitted:
                raise ValueError("repeated FFN call during calibration")
            block = fit_ffn(*(state[k].numpy() for k in keys), args[0].detach().numpy(),
                            mask, ids[i], damping=damping)
            for key, array in zip(keys, block[:3], strict=True):
                state[key] = torch.from_numpy(array)
            fitted.add(i)

        return before_consumer

    with torch.no_grad(), ExitStack() as hooks:
        for i, layer in enumerate(model.encoder.layer):
            handle = layer.output.dense.register_forward_pre_hook(capture(i))
            hooks.callback(handle.remove)
        model(input_ids=input_ids, attention_mask=attention_mask)
    if len(fitted) != len(ids):
        raise ValueError("incomplete FFN calibration")

    sizes["intermediate_size"] = len(ids[0])
    with torch.random.fork_rng(devices=[]):
        compact = BertModel(BertConfig(**sizes, attn_implementation="eager"))
    compact.load_state_dict(state, strict=True)
    return compact.eval()


def save_bert(model, directory) -> tuple[ArtifactFile, ...]:
    """Pin the tiny fixture's two files in memory before writing a fresh directory."""
    from safetensors.torch import save

    config = dict(model_type="bert", architectures=["BertModel"], **_dimensions(model))
    payloads = (
        ("config.json", "config", json.dumps(config, sort_keys=True).encode()),
        ("model.safetensors", "weights", save(model.state_dict(), metadata={"format": "pt"})),
    )
    pins = tuple(ArtifactFile(name, role, len(data), sha256(data).hexdigest())
                 for name, role, data in payloads)
    directory = Path(directory)
    directory.mkdir()
    for name, _, data in payloads:
        with (directory / name).open("xb") as stream:
            stream.write(data)
    return pins
