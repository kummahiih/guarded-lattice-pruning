"""Check settings bookkeeping without importing the optional backend."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from guarded_lattice_pruning._torch_precision_scope import audited_precision


class PrecisionScopeTests(unittest.TestCase):
    def setUp(self):
        self.autocast = {"cpu": True, "cuda": True}
        self.gemm = {
            "mkldnn": SimpleNamespace(fp32_precision="bf16"),
            "cuda": SimpleNamespace(fp32_precision="tf32"),
        }
        self.backends = SimpleNamespace(
            **{name: SimpleNamespace(matmul=op) for name, op in self.gemm.items()},
            _get_fp32_precision_state=lambda key: {key: self.modes()[key.split(".")[0]]},
        )
        stub = SimpleNamespace(
            backends=self.backends,
            autocast=lambda name, enabled: patch.dict(self.autocast, {name: enabled}),
        )
        modules = patch.dict(sys.modules, torch=stub)
        modules.start()
        self.addCleanup(modules.stop)

    def modes(self):
        return {name: op.fp32_precision for name, op in self.gemm.items()}

    def test_nested_exception_restores_only_selected_matmul_and_autocast(self):
        for device, backend in (("cuda", "cuda"), ("cpu", "mkldnn")):
            target = SimpleNamespace(type=device)
            before = self.modes()
            with self.subTest(device=device), self.assertRaisesRegex(ValueError, "audit"):
                with audited_precision(target):
                    with audited_precision(target):
                        self.assertFalse(self.autocast[device])
                    self.assertFalse(self.autocast[device])
                    self.assertEqual(self.modes(), before | {backend: "ieee"})
                    raise ValueError("audit")
            self.assertEqual(self.modes(), before)
            self.assertEqual(self.autocast, {"cpu": True, "cuda": True})

    def test_inherited_precision_does_not_become_a_permanent_override(self):
        self.backends._get_fp32_precision_state = lambda key: {key: "none"}
        with audited_precision(SimpleNamespace(type="cuda")):
            self.assertEqual(self.gemm["cuda"].fp32_precision, "ieee")
        self.assertEqual(self.gemm["cuda"].fp32_precision, "none")

    def test_missing_snapshot_fails_before_changing_matmul(self):
        del self.backends._get_fp32_precision_state
        with self.assertRaisesRegex(RuntimeError, "cannot save"), audited_precision(
            SimpleNamespace(type="cpu")
        ):
            self.fail("entered without a restorable configuration")
        self.assertTrue(self.autocast["cpu"])
        self.assertEqual(self.gemm["mkldnn"].fp32_precision, "bf16")
