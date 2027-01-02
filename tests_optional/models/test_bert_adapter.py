"""Two-block CPU BERT fixture with synthetic inputs and weights only.

The default run needs the GLP-22 profile and inventory plus OS network denial.
GLP23_LOCAL_DEV=1 opts into desktop development for this fixture alone.
"""

from contextlib import ExitStack
from datetime import date
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from guarded_lattice_pruning.framework_profile import _RUNTIME, check_local_bert, check_profile


SIZES = dict(vocab_size=37, hidden_size=8, intermediate_size=12, num_hidden_layers=2,
             num_attention_heads=2, max_position_embeddings=32, type_vocab_size=2)
KEEP = ((0, 2, 4, 5, 8, 11), (1, 3, 5, 6, 9, 10))
DAMPING = 1e-4
CALIBRATION = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 0, 0], [11, 12, 13, 0, 0, 0]]
EXAMPLES = ([[14, 15, 16, 17], [18, 19, 0, 0]], [[20, 21, 22, 23, 24]])


def _environment(home):
    return dict(_RUNTIME["environment"], HOME=home, HF_HOME=str(Path(home) / "hub"),
                CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1")


def _check_launch():
    # This exception belongs only to the generated fixture. Never change the
    # framework review or pass the development flag to the stock reload process.
    if os.environ.get("GLP23_LOCAL_DEV") == "1":
        if "GLP_FRAMEWORK_PROFILE" in os.environ or "GLP_FRAMEWORK_INVENTORY" in os.environ:
            raise RuntimeError("Run desktop development separately from a GLP-22 review")
        print("GLP-23 local development only (synthetic CPU BERT, no formal acceptance)",
              file=sys.stderr)
        return

    record = Path(__file__).resolve().parents[2] / "doc/results/glp-22/profile.json"
    profile = Path(os.environ.get("GLP_FRAMEWORK_PROFILE", record))
    observed = os.environ.get("GLP_FRAMEWORK_INVENTORY")
    inventory = json.loads(Path(observed).read_bytes()) if observed else {}
    review = check_profile(json.loads(profile.read_bytes()), inventory, as_of=date.today())
    if review.holds:
        raise RuntimeError(f"GLP-22 framework hold: {review.holds[0]}")


def setUpModule():
    global torch, BertConfig, BertModel, narrow_bert, save_bert
    _check_launch()
    home = unittest.enterModuleContext(TemporaryDirectory())
    unittest.enterModuleContext(patch.dict(os.environ, _environment(home), clear=True))
    for target in ("socket.socket.connect", "socket.socket.sendto", "socket.getaddrinfo"):
        call = unittest.enterModuleContext(patch(target, side_effect=AssertionError(target)))
        unittest.addModuleCleanup(call.assert_not_called)

    import torch
    from transformers import BertConfig, BertModel
    from guarded_lattice_pruning.bert_adapter import narrow_bert, save_bert


def _batch(rows):
    tokens = torch.tensor(rows)
    return dict(input_ids=tokens, attention_mask=tokens.ne(0).long())


def _fixture():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(23)
        model = BertModel(BertConfig(**SIZES, attn_implementation="eager"))
        for i, layer in enumerate(model.encoder.layer):
            # Zero biases would make a missing slice or copy invisible.
            layer.intermediate.dense.bias.copy_((torch.arange(12) + i + 1) / 200)
            layer.output.dense.bias.copy_((torch.arange(8) + i + 1) / 100)
    return model.eval()


def _outputs(model, rows):
    with torch.no_grad():
        result = model(**_batch(rows))
    return result.last_hidden_state, result.pooler_output


def _parameters(model):
    return sum(t.numel() for t in model.parameters())


class BertAdapterTests(unittest.TestCase):
    def setUp(self):
        self.model = _fixture()
        self.before = {k: v.clone() for k, v in self.model.state_dict().items()}
        self.batch = _batch(CALIBRATION)

    def tearDown(self):
        self.assertFalse(self.model.training)
        self.assertEqual(self.model.config.intermediate_size, 12)
        self.assertEqual(self.model.state_dict().keys(), self.before.keys())
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, self.before[name]), name)
        for layer in self.model.encoder.layer:
            self.assertFalse(layer.output.dense._forward_pre_hooks)

    def narrow(self, request=KEEP):
        return narrow_bert(self.model, request, **self.batch, damping=DAMPING)

    def test_no_op_is_an_independent_stock_copy(self):
        copy = self.narrow((tuple(range(12)),) * 2)
        self.assertIs(type(copy), BertModel)
        self.assertIsNot(copy.config, self.model.config)
        self.assertEqual(_parameters(copy), _parameters(self.model))
        for name, value in copy.state_dict().items():
            self.assertTrue(torch.equal(value, self.before[name]), name)
            self.assertNotEqual(value.data_ptr(), self.model.state_dict()[name].data_ptr())
        for rows in EXAMPLES:
            torch.testing.assert_close(_outputs(copy, rows), _outputs(self.model, rows),
                                       atol=0, rtol=0)

    def test_invalid_requests_fail_before_forward(self):
        with patch.object(self.model, "forward", side_effect=AssertionError("unexpected pass")):
            for request in (
                KEEP[:1], KEEP + KEEP[:1], ((), ()), ((1, 2), (0,)), ((0, 1), (2, 2)),
                ((1, 0), (2, 3)), ((-1,), (1,)), ((0,), (12,)), ((True,), (1,)),
            ):
                with self.subTest(request=request), self.assertRaises((ValueError, TypeError)):
                    self.narrow(request)

    def test_failed_fit_removes_capture_hooks(self):
        with self.assertRaisesRegex(ValueError, "damping"):
            narrow_bert(self.model, KEEP, **self.batch, damping=-1)

    def test_physical_shapes_slices_and_zero_padded_refit(self):
        # Obtain independent reference rows at the output of each GELU.
        rows = []
        with ExitStack() as hooks, torch.no_grad():
            for layer in self.model.encoder.layer:
                handle = layer.intermediate.register_forward_hook(
                    lambda module, args, out: rows.append(out[self.batch["attention_mask"].bool()])
                )
                hooks.callback(handle.remove)
            self.model(**self.batch)

        compact = self.narrow()
        self.assertIs(type(compact), BertModel)
        self.assertFalse(compact.training)
        self.assertEqual(compact.config.intermediate_size, 6)
        self.assertEqual(_parameters(self.model) - _parameters(compact), 2 * (2 * 8 + 1) * 6)
        expected = self.before.copy()
        wide = _fixture()
        for i, (ids, valid) in enumerate(zip(KEEP, rows, strict=True)):
            self.assertEqual(tuple(valid.shape), (13, 12))
            prefix = f"encoder.layer.{i}."
            for field in ("weight", "bias"):
                key = prefix + "intermediate.dense." + field
                expected[key] = self.before[key][list(ids)]

            # Solve on the actual rows with explicit regularization rows.
            key = prefix + "output.dense.weight"
            extra = torch.eye(12, dtype=torch.float64) * (len(valid) * DAMPING) ** 0.5
            design = torch.cat((valid.double(), extra))
            target = design @ self.before[key].double().T
            fitted = torch.linalg.lstsq(design[:, list(ids)], target, driver="gels").solution.T
            expected[key] = fitted.float()
            self.assertFalse(torch.equal(expected[key], self.before[key][:, list(ids)]))
            with torch.no_grad():
                consumer = wide.encoder.layer[i].output.dense.weight
                consumer.zero_()
                consumer[:, list(ids)] = expected[key]

        self.assertEqual(compact.state_dict().keys(), expected.keys())
        for name, tensor in compact.state_dict().items():
            self.assertEqual(tensor.shape, expected[name].shape, name)
            if name in {f"encoder.layer.{i}.output.dense.weight" for i in range(2)}:
                torch.testing.assert_close(tensor, expected[name], atol=1e-8, rtol=1e-6)
            else:
                self.assertTrue(torch.equal(tensor, expected[name]), name)

        executed = []
        with ExitStack() as hooks:
            for layer in compact.encoder.layer:
                for linear in (layer.intermediate.dense, layer.output.dense):
                    handle = linear.register_forward_hook(
                        lambda module, args, out: executed.append((args[0].size(-1), out.size(-1)))
                    )
                    hooks.callback(handle.remove)
            for example in EXAMPLES:
                torch.testing.assert_close(_outputs(compact, example), _outputs(wide, example),
                                           atol=2e-6, rtol=2e-5)
        self.assertEqual(executed, [(8, 6), (6, 8)] * 4)

    def reload(self, model, base, width):
        root = base / "model"
        pins = save_bert(model, root)
        config = dict(SIZES, intermediate_size=width, model_type="bert", architectures=["BertModel"])
        self.assertEqual(json.loads((root / "config.json").read_bytes()), config)
        self.assertEqual({p.name for p in root.iterdir()}, {"config.json", "model.safetensors"})
        for path in root.iterdir():
            path.chmod(0o400)
        root.chmod(0o500)
        self.addCleanup(root.chmod, 0o700)

        # The local fixture's revision identifies its generated bytes, not a Hub commit.
        files = [pin._asdict() for pin in pins]
        revision = sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:40]
        manifest = dict(kind="model", source="fixture/local-bert", revision=revision,
                        license="synthetic", license_review="generated test weights", files=files,
                        limits=dict(max_files=2, max_file_bytes=1 << 20, max_total_bytes=1 << 20))
        raw = json.dumps(manifest).encode()
        (base / "manifest.json").write_bytes(raw)
        snapshot = check_local_bert(dict(_RUNTIME, tokenizer_class=None), root,
                                    base / "manifest.json", trusted_sha256=sha256(raw).hexdigest())
        request = dict(
            pins={f.path: f.sha256 for f in snapshot.files},
            config=config, shapes={k: list(v.shape) for k, v in model.state_dict().items()},
            examples=[(x, _batch(x)["attention_mask"].tolist()) for x in EXAMPLES],
        )
        home = self.enterContext(TemporaryDirectory())
        child = Path(__file__).with_name("_reload_bert.py").resolve()
        result = subprocess.run(
            [sys.executable, "-I", "-B", str(child), str(root.resolve())],
            cwd=home, env=_environment(home), input=json.dumps(request), text=True,
            stdout=subprocess.PIPE, timeout=90, check=True,
        )
        for example, output in zip(EXAMPLES, json.loads(result.stdout), strict=True):
            actual = tuple(torch.tensor(x) for x in output)
            torch.testing.assert_close(actual, _outputs(model, example), atol=2e-6, rtol=2e-5)
        sizes = {f.path: f.size_bytes for f in snapshot.files}
        print(f"width {width}, parameters {_parameters(model)}, file bytes {sizes}, "
              f"total bytes {snapshot.total_bytes}")
        return sizes

    def test_strict_offline_reload_in_a_clean_interpreter(self):
        full = self.reload(self.model, Path(self.enterContext(TemporaryDirectory())), 12)
        compact = self.reload(self.narrow(), Path(self.enterContext(TemporaryDirectory())), 6)
        self.assertLess(compact["model.safetensors"], full["model.safetensors"])
        self.assertLess(sum(compact.values()), sum(full.values()))
