"""Local loading and tokenization using a generated tiny encoder only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_minilm_trial import setUpModule


class LocalEncoderTests(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import BertConfig, BertModel
        from guarded_lattice_pruning import _minilm_local as local
        from guarded_lattice_pruning.minilm_preflight import _TINY

        self.local = local
        self.enterContext(patch.object(local, "_MINILM", _TINY))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        sizes = _TINY._asdict()
        config = dict(sizes, model_type="bert", architectures=["BertModel"])
        (self.root / "config.json").write_text(json.dumps(config))
        vocab = ["[PAD]"] + [f"[unused{i}]" for i in range(99)]
        vocab += ["[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "cat", "dog", "##s"]
        (self.root / "vocab.txt").write_text("\n".join(vocab) + "\n")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(25)
            self.source = BertModel(BertConfig(**sizes, attn_implementation="eager")).eval()
        self.state = self.source.state_dict()
        self.state[local._POSITION_IDS] = torch.arange(256).reshape(1, -1)

    def load(self, state):
        from safetensors.torch import save_file

        save_file(state, str(self.root / "model.safetensors"), metadata={"format": "pt"})
        return self.local.load_teacher(self.root)

    def test_strict_roundtrip_wordpiece_and_pooling(self):
        import numpy as np
        import torch

        model, tokenize = self.load(self.state)
        for key, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, self.state[key]), key)
        ids = tokenize("A CÁTS dog")
        self.assertEqual(ids, (101, 104, 105, 107, 106, 102))
        self.assertEqual(tokenize("a " * 254 + "dog"), (101,) + (104,) * 254 + (102,))
        with torch.no_grad():
            tokens = torch.tensor([ids])
            output = self.source(input_ids=tokens, attention_mask=torch.ones_like(tokens))
            mean = output.last_hidden_state.mean(1)[0].numpy()
        actual = self.local.encode(model, ids)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, mean / np.linalg.norm(mean), rtol=1e-5, atol=1e-5)
        for bad in ((), (0,), (108,), (1,) * 257):
            with self.assertRaises(ValueError):
                self.local.encode(model, bad)

    def test_unexpected_or_invalid_state(self):
        import torch

        key = "pooler.dense.bias"
        for change in ({self.local._POSITION_IDS: torch.zeros(1, 256, dtype=torch.int64)},
                       {"extra": torch.ones(1)}, {key: self.state[key].double()},
                       {key: torch.full((8,), float("nan"))}):
            with self.assertRaises(ValueError):
                self.load(self.state | change)
        del self.state[self.local._POSITION_IDS]
        with self.assertRaisesRegex(ValueError, "position IDs"):
            self.load(self.state)
