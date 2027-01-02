"""Offline, generated Safetensors only. Run on CPU and the named CUDA device."""

from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save
from torch.nn import functional as F

from guarded_lattice_pruning import ajax_reader as reader
from guarded_lattice_pruning.ajax_mlp import _gated
from guarded_lattice_pruning.gpu_memory import MemoryPolicy
from guarded_lattice_pruning.torch_backend import TorchPolicy


DEVICE = torch.device(os.environ.get("GLP_TEST_DEVICE", "cpu"))
POLICY = TorchPolicy(str(DEVICE), MemoryPolicy(free_gpu_bytes=1 << 30))
FIRST = "model-00001-of-00002.safetensors"
SECOND = "model-00002-of-00002.safetensors"
ADAPTER = "ajax-adapter/adapter_model.safetensors"
LAYER = "model.language_model.layers."
GATE, UP, DOWN = (f"{LAYER}0.mlp.{name}_proj" for name in ("gate", "up", "down"))
QUERY = LAYER + "0.self_attn.q_proj"
OUTSIDE = LAYER + "1.self_attn.q_proj"
DTYPES = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16"}


def factor(target, side):
    return f"base_model.model.{target}.lora_{side}.weight"


def matrix(rows, columns, seed, dtype=torch.float32):
    # Small binary fractions make the fixture exact in every storage type.
    x = torch.arange(rows * columns).reshape(rows, columns)
    return (((x + seed) % 11 - 5) / 8).to(dtype)


def encode(value):
    return json.dumps(value).encode()


class AjaxReaderTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "generated"
        self.manifest = Path(temp.name) / "review.json"
        self.shards = {FIRST: {}, SECOND: {}, ADAPTER: {}}
        self.config = dict(
            model_type="qwen3_5", architectures=["Qwen3_5ForConditionalGeneration"],
            text_config=dict(num_hidden_layers=2, hidden_size=4, intermediate_size=8,
                             hidden_act="silu"),
        )
        self.adapter = dict(
            peft_type="LORA", base_model_name_or_path="fixture/ajax", revision="1234abcd" * 5,
            fan_in_fan_out=False, r=2, lora_alpha=3, target_modules=[OUTSIDE, DOWN, QUERY, GATE],
            rank_pattern={DOWN: 1}, alpha_pattern={DOWN: 2},
        )
        # The selected MLP crosses shards. Both shards also contain unrelated weights.
        first, second = self.shards[FIRST], self.shards[SECOND]
        for i in range(2):
            prefix = f"{LAYER}{i}.mlp."
            first[prefix + "gate_proj.weight"] = matrix(8, 4, i, torch.bfloat16)
            second[prefix + "up_proj.weight"] = matrix(8, 4, i + 2, torch.float16)
            second[prefix + "down_proj.weight"] = matrix(4, 8, i + 4, torch.bfloat16)
        for i, target in enumerate((QUERY, OUTSIDE)):
            first[target + ".weight"] = matrix(4, 4, i + 3)
        for i, target in enumerate((GATE, DOWN, QUERY, OUTSIDE)):
            rows, cols = (first | second)[target + ".weight"].shape
            rank = 1 if target == DOWN else 2
            self.shards[ADAPTER][factor(target, "A")] = matrix(rank, cols, i + 1)
            self.shards[ADAPTER][factor(target, "B")] = matrix(rows, rank, i + 5)

    def stage(self, *, change=None):
        descriptions, index = {}, {}
        files = {
            "config.json": ("config", encode(self.config)),
            "ajax-adapter/adapter_config.json": ("adapter_config", encode(self.adapter)),
        }
        for shard, weights in self.shards.items():
            for name, value in weights.items():
                descriptions[name] = dict(shard=shard, dtype=DTYPES[value.dtype],
                                          shape=list(value.shape))
                if shard != ADAPTER:
                    index[name] = shard
            role = "adapter_weights" if shard == ADAPTER else "weights"
            files[shard] = (role, save(weights, metadata={"format": "pt"}))
        files["tensors.json"] = ("tensors", encode(descriptions))
        files["model.safetensors.index.json"] = ("index", encode(dict(weight_map=index)))
        if change:
            change(files)
        entries = []
        for name, (role, raw) in files.items():
            entries.append(dict(path=name, role=role, size_bytes=len(raw),
                                sha256=sha256(raw).hexdigest()))
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        raw = encode(dict(
            kind="ajax", source="fixture/ajax", revision="1234abcd" * 5,
            license="fixture", license_review="fixture/both", files=entries,
            limits=dict(max_files=7, max_file_bytes=1 << 16, max_total_bytes=1 << 18),
        ))
        self.manifest.write_bytes(raw)
        return sha256(raw).hexdigest()

    def read(self, pin, block=0, policy=POLICY):
        return reader.read_ajax_block(self.root, self.manifest, block,
                                      trusted_sha256=pin, policy=policy)

    def test_zero_deletion_active_and_folded_outputs(self):
        pin = self.stage()
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        with (
            patch("torch.load", side_effect=AssertionError("pickle loader")),
            patch("socket.socket.connect", side_effect=AssertionError("network")),
            patch("socket.getaddrinfo", side_effect=AssertionError("DNS")),
            torch.autocast(DEVICE.type),
        ):
            block = self.read(pin)
        audit = block.audit
        self.assertEqual(audit.manifest_sha256, pin)
        self.assertEqual(audit.verified_bytes, sum(map(len, before.values())))
        self.assertEqual(audit.device, DEVICE)
        self.assertEqual(audit.dtype, torch.float64)
        self.assertEqual({t.dtype for t in audit.loaded}, {"F16", "BF16", "F32"})
        self.assertEqual({u.target.name: (u.rank, u.scale) for u in audit.folded},
                         {GATE + ".weight": (2, Fraction(3, 2)), DOWN + ".weight": (1, 2)})
        self.assertEqual({u.target.name for u in audit.remaining},
                         {QUERY + ".weight", OUTSIDE + ".weight"})
        for value in (block.gate, block.up, block.down):
            self.assertEqual(value.device, DEVICE)
            self.assertEqual(value.dtype, torch.float64)
            self.assertFalse(value.requires_grad)

        original = self.shards[FIRST] | self.shards[SECOND] | self.shards[ADAPTER]

        def weight(name):
            return original[name].to(device=DEVICE, dtype=torch.float64)

        def active(x, module, scale):
            base = x @ weight(module + ".weight").T
            projected = x @ weight(factor(module, "A")).T
            return base + scale * (projected @ weight(factor(module, "B")).T)

        def teacher(x, repeats):
            # Apply A and B to activations separately, with fixed known scales.
            gate = active(x, GATE, repeats * 1.5)
            up = x @ weight(UP + ".weight").T
            return active(gate * gate.sigmoid() * up, DOWN, repeats * 2)

        x = matrix(6, 4, 7).to(device=DEVICE, dtype=torch.float64).reshape(2, 3, 4)
        torch.testing.assert_close(block.up, weight(UP + ".weight"), rtol=0, atol=0)
        actual = F.linear(_gated(x, block.gate, block.up), block.down)
        expected = teacher(x, 1)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
        for wrong in (0, 2):
            self.assertFalse(torch.allclose(actual, teacher(x, wrong)))
        torch.testing.assert_close(active(actual, OUTSIDE, 1.5), active(expected, OUTSIDE, 1.5),
                                   rtol=1e-9, atol=1e-11)
        again = self.read(pin)
        torch.testing.assert_close(again.gate, block.gate, rtol=0, atol=0)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

    def test_selective_materialization_and_handle_cleanup(self):
        pin = self.stage()
        native_open = reader.safe_open
        opened, closed, reads = [], [], []
        fail = None

        @contextmanager
        def observed(path, **options):
            self.assertEqual(options, {"framework": "pt", "device": "cpu"})
            self.assertEqual(opened, closed)
            with native_open(path, **options) as handle:
                opened.append(path)

                def get(name):
                    reads.append(name)
                    if name == fail:
                        raise RuntimeError("interrupted read")
                    return handle.get_tensor(name)

                try:
                    yield SimpleNamespace(get_tensor=get)
                finally:
                    closed.append(path)

        with patch.object(reader, "safe_open", observed):
            block = self.read(pin)
            self.assertEqual(opened, closed)
            self.assertEqual(len(opened), 3)
            expected = [n + ".weight" for n in (GATE, UP, DOWN)]
            expected += [factor(n, side) for n in (GATE, DOWN) for side in "AB"]
            self.assertCountEqual(reads, expected)
            self.assertCountEqual((t.name for t in block.audit.loaded), expected)
            reads.clear()
            other = self.read(pin, 1)
            self.assertEqual(other.audit.folded, ())
            self.assertEqual(len(other.audit.remaining), 4)
            self.assertEqual(len(reads), 3)
            self.assertTrue(all(name.startswith(LAYER + "1.mlp.") for name in reads))
            self.assertEqual(len(opened), 5)
            fail = factor(GATE, "B")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.read(pin)
            self.assertEqual(opened, closed)

    def test_reject_before_mapping_on_tamper_link_or_bad_pin(self):
        pin = self.stage()
        path = self.root / SECOND
        with patch.object(reader, "safe_open") as opening:
            with self.assertRaises(ValueError):
                self.read("0" * 64)
            original = path.read_bytes()
            path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.read(pin)
            path.write_bytes(original)
            outside = path.rename(self.root.parent / "other")
            path.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "links"):
                self.read(pin)
            opening.assert_not_called()

    def test_repinned_bad_ranges_or_role_prevent_any_materialization(self):
        def overlap(files):
            role, raw = files[SECOND]
            n = int.from_bytes(raw[:8], "little")
            header = json.loads(raw[8:8 + n])
            # Move two equal-size tensors onto the same bytes.
            header[UP + ".weight"]["data_offsets"] = header[DOWN + ".weight"]["data_offsets"]
            data = encode(header)
            data += b" " * (-len(data) % 8)
            files[SECOND] = role, len(data).to_bytes(8, "little") + data + raw[8 + n:]

        def truncate(files):
            files[ADAPTER] = "adapter_weights", files[ADAPTER][1][:-1]

        def role(files):
            files[FIRST] = "tokenizer", files[FIRST][1]

        with patch.object(reader, "safe_open") as opening:
            for change in (overlap, truncate, role):
                pin = self.stage(change=change)
                with self.subTest(change=change.__name__), self.assertRaises(ValueError):
                    self.read(pin)
            opening.assert_not_called()

    def test_reject_incompatible_adapters_even_outside_selection(self):
        with patch.object(reader, "safe_open") as opening:
            for change in (
                dict(revision="a" * 40), dict(base_model_name_or_path="fixture/other"),
                dict(fan_in_fan_out=True), dict(use_rslora=True), dict(use_dora=True),
                dict(alpha_pattern={"gate_proj": 5}), dict(rank_pattern={DOWN: 2}),
                dict(target_modules=[GATE, GATE, QUERY, OUTSIDE]),
            ):
                with patch.dict(self.adapter, change), self.subTest(change=change):
                    pin = self.stage()
                    with self.assertRaises(ValueError):
                        self.read(pin)
            key = factor(OUTSIDE, "B")
            with patch.dict(self.shards[ADAPTER]):
                del self.shards[ADAPTER][key]
                pin = self.stage()
                with self.assertRaisesRegex(ValueError, "missing required"):
                    self.read(pin)
            key = factor(GATE, "A")
            self.shards[ADAPTER][key] = self.shards[ADAPTER][key].T.contiguous()
            pin = self.stage()
            with self.assertRaisesRegex(ValueError, "incompatible"):
                self.read(pin)
            opening.assert_not_called()

    def test_refuse_tight_memory_and_unavailable_device_before_loading(self):
        pin = self.stage()
        plan = self.read(pin).audit.plan
        self.assertTrue(plan.accepted)
        self.assertEqual(plan.temp_bytes, 0)
        work = plan.host if DEVICE.type == "cpu" else plan.additional_gpu
        self.assertEqual(work["projections"], 3 * 8 * 4 * 8)
        self.assertEqual(work["factors"], (2 * 4 + 8 * 2) * 8)
        limits = [dict(host_cap_bytes=plan.host_bytes - 1)]
        if DEVICE.type == "cuda":
            limits.extend([dict(gpu_cap_bytes=plan.total_gpu_bytes - 1),
                           dict(free_gpu_bytes=plan.additional_gpu_bytes - 1)])
        with patch.object(reader, "safe_open") as opening:
            for limit in limits:
                with self.subTest(limit=limit), self.assertRaises(MemoryError):
                    self.read(pin, policy=POLICY._replace(memory=POLICY.memory._replace(**limit)))
            with self.assertRaises(RuntimeError):
                self.read(pin, policy=POLICY._replace(device=f"cuda:{torch.cuda.device_count()}"))
            for block, error in ((-1, ValueError), (2, ValueError), (False, TypeError)):
                with self.assertRaises(error):
                    self.read(pin, block)
            opening.assert_not_called()

    def test_nonfinite_factor_rejects_the_block(self):
        self.shards[ADAPTER][factor(GATE, "A")][0, 0] = float("nan")
        pin = self.stage()
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.read(pin)
