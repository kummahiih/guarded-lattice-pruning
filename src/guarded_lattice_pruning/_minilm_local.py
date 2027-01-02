"""Local MiniLM only. The caller verifies immutable inputs before importing."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import BertConfig, BertModel, BertTokenizer

from ._minilm_retrieval import embedding
from .bert_adapter import _dimensions
from .minilm_preflight import _MINILM, _POSITION_IDS


def _wordpiece(path, vocab_size):
    with path.open(encoding="utf-8") as stream:
        vocab = {word.rstrip("\n"): i for i, word in enumerate(stream)}
    tokenizer = BertTokenizer(
        vocab=vocab, do_lower_case=True, tokenize_chinese_chars=True, strip_accents=None,
        truncation_side="right", padding_side="right", model_max_length=256,
    )
    special = (tokenizer.pad_token_id, tokenizer.unk_token_id, tokenizer.cls_token_id,
               tokenizer.sep_token_id, tokenizer.mask_token_id)
    if (len(vocab) != vocab_size or tokenizer.get_vocab() != vocab
            or special != (0, 100, 101, 102, 103)):
        raise ValueError("unexpected MiniLM vocabulary or special token IDs")

    def tokenize(text):
        ids = tuple(tokenizer(text, add_special_tokens=True, truncation=True, max_length=256,
                              padding=False)["input_ids"])
        if not 2 <= len(ids) <= 256 or ids[0] != 101 or ids[-1] != 102 or 0 in ids:
            raise ValueError("invalid unpadded WordPiece sequence")
        return ids

    return tokenize


def load_teacher(model_dir: Path):
    """Populate a stock CPU encoder from the preflighted three-file snapshot."""
    sizes = _MINILM._asdict()
    config = json.loads((model_dir / "config.json").read_bytes())
    if config != dict(sizes, architectures=["BertModel"], model_type="bert"):
        raise ValueError("unexpected MiniLM configuration")
    tokenize = _wordpiece(model_dir / "vocab.txt", _MINILM.vocab_size)
    # Construct only from fixed dimensions. Never pass staged metadata to a loader.
    with torch.random.fork_rng(devices=[]):
        model = BertModel(BertConfig(**sizes, attn_implementation="eager")).eval()
    state = load_file(str(model_dir / "model.safetensors"), device="cpu")
    position_ids = state.pop(_POSITION_IDS, None)
    if (position_ids is None or position_ids.dtype != torch.int64
            or not torch.equal(position_ids, model.embeddings.position_ids)):
        raise ValueError("invalid legacy BERT position IDs")
    expected = model.state_dict()
    if state.keys() != expected.keys() or any(
        t.dtype != torch.float32 or t.shape != expected[key].shape for key, t in state.items()
    ):
        raise ValueError("unexpected MiniLM parameter layout")
    model.load_state_dict(state, strict=True)
    _dimensions(model)  # Check stock settings, CPU dtype and finiteness after loading.
    return model, tokenize


@torch.inference_mode()
def encode(model, tokens, length=256):
    """Return one normalized FP32 embedding, excluding right padding."""
    if (type(length) is not int or not 0 < len(tokens) <= length <= 256
            or length > model.config.max_position_embeddings
            or any(type(i) is not int or not 0 < i < model.config.vocab_size for i in tokens)):
        raise ValueError("expected unpadded token IDs within the sequence limit")
    ids = torch.tensor([tuple(tokens) + (0,) * (length - len(tokens))], device="cpu")
    mask = ids.ne(0).long()
    hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
    return embedding(hidden.numpy(), mask.numpy())
