"""Synthetic FP64 blocks only. Repeat with GLP_TEST_DEVICE=cuda:0 on the desktop."""

import math
import os
import unittest
from unittest.mock import patch

import torch

from guarded_lattice_pruning.ajax_mlp import compact_gated_mlp
from guarded_lattice_pruning.gpu_memory import MemoryPolicy
from guarded_lattice_pruning.torch_backend import TorchPolicy


DEVICE = torch.device(os.environ.get("GLP_TEST_DEVICE", "cpu"))
POLICY = TorchPolicy(str(DEVICE), MemoryPolicy(free_gpu_bytes=1 << 30), chunk_rows=3)
KEEP = (0, 3, 5, 7)


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)


def strided(tensor):
    return torch.stack((tensor, tensor), dim=-1)[..., 0]


def products(x, gate, up):
    # Independent reference, including the SiLU nonlinearity.
    pre = x @ gate.T
    return (pre * pre.sigmoid()) * (x @ up.T)


class AjaxMLPTests(unittest.TestCase):
    def setUp(self):
        eye = torch.eye(4, device=DEVICE, dtype=torch.float64)
        self.gate = torch.cat((eye, -eye))
        self.up = torch.cat((eye, 2 * eye))
        self.down = torch.cat((eye, 2 * eye), dim=1)
        self.rows = torch.cat((eye, -eye))
        self.fresh = eye.new_tensor([
            [[0.25, -0.5, 1.5, 1], [1, 2, -1, 0]],
            [[-1, 0, 1.25, 0.5], [2, 0.5, 0, -0.75]],
        ])

    def compact(self, **changes):
        args = dict(gate=self.gate, up=self.up, down=self.down, batches=(self.rows,),
                    retained=KEEP, policy=POLICY)
        return compact_gated_mlp(**(args | changes))

    def test_physical_weights_original_order_and_device(self):
        result = self.compact(retained=iter(reversed(KEEP)), up_retained=KEEP)
        self.assertEqual(result.retained, KEEP)
        close(result.gate, self.gate[list(KEEP)])
        close(result.up, self.up[list(KEEP)])
        old = (self.gate, self.up, self.down)
        new = (result.gate, result.up, result.down)
        self.assertEqual(sum(t.numel() for t in old), 96)
        self.assertEqual(sum(t.numel() for t in new), 48)
        for t in new:
            self.assertEqual(t.shape, (4, 4))
            self.assertTrue(t.is_contiguous())
            self.assertEqual(t.device, DEVICE)
            self.assertEqual(t.dtype, torch.float64)
            self.assertFalse(t.requires_grad)
            self.assertIsNone(t.grad_fn)
        for audit in (result.calibration, result.fit.audit):
            self.assertEqual(audit.device, DEVICE)
            self.assertEqual(audit.dtype, torch.float64)
            self.assertTrue(audit.plan.accepted)
        self.assertEqual(result.calibration.valid_rows, 8)
        self.assertEqual(result.calibration.transfer_bytes, 0)
        self.assertEqual(result.calibration.converted_rows, 0)
        self.assertIsNone(result.fit.bias)
        self.assertEqual(result.fit.damping, 0)
        self.assertLessEqual(result.fit.audit.scaled_residual, result.fit.audit.tolerance)

    def test_full_rank_gated_refit_and_loss(self):
        z = products(self.rows, self.gate, self.up)
        self.assertEqual(torch.linalg.matrix_rank(z).item(), 8)
        result = self.compact()
        # Each pair of channels has columns (a,b) and -2(b,a) on its
        # two active rows, where a=sigmoid(1), b=sigmoid(-1).
        c = 1 / math.cosh(1)  # 2ab / (a² + b²)
        expected = self.down.new_tensor([
            [1 - 4 * c, 0, 0, 0],
            [0, 0, 2 - c / 2, 0],
            [0, 0, 0, 0],
            [0, 1, 0, 2],
        ])
        close(result.down, expected)
        error = z[:, list(KEEP)] @ result.down.T - z @ self.down.T
        loss = error.square().sum().item() / len(z)
        close(result.fit.raw_loss, loss)
        close(result.fit.optimized_loss, loss)
        close(loss, 1.644060085704982)

    def test_fresh_residuals_match_padded_refit_and_measure_teacher_error(self):
        result = self.compact()
        x = strided(self.fresh)
        before = x.clone()
        z = products(x, self.gate, self.up)
        padded = torch.zeros_like(self.down)
        padded[:, list(KEEP)] = result.down
        compact = x + result(x)
        self.assertEqual(compact.shape, (2, 2, 4))
        self.assertEqual(compact.device, DEVICE)
        close(compact, x + z @ padded.T)
        close(x, before)
        teacher = x + z @ self.down.T
        max_error = (compact - teacher).abs().max().item()
        close(max_error, 7.225622217473785)
        print(f"AJAX-02 {DEVICE} fresh max absolute teacher error {max_error:.12g}")

    def test_no_deletion_is_an_independent_copy(self):
        result = self.compact(retained=range(8))
        self.assertEqual(result.retained, tuple(range(8)))
        self.assertEqual(result.fit.raw_loss, 0)
        for old, new in zip((self.gate, self.up, self.down),
                            (result.gate, result.up, result.down), strict=True):
            self.assertNotEqual(old.data_ptr(), new.data_ptr())
            close(old, new)
        close(result(self.fresh), products(self.fresh, self.gate, self.up) @ self.down.T)

    def test_uneven_one_shot_batches_ignore_padding_and_preserve_inputs(self):
        pad = self.rows.new_full((3, 4), math.nan)
        pad[1].fill_(math.inf)
        rows = strided(torch.cat((
            self.rows[:3], pad[:2], self.rows[3:4], pad[2:], self.rows[4:],
        ))).requires_grad_()
        valid = [True] * 3 + [False, False, True, False] + [True] * 4
        mask = strided(torch.tensor(valid, device=DEVICE))
        weights = tuple(strided(t).requires_grad_() for t in (self.gate, self.up, self.down))
        inputs = (*weights, rows, mask)
        before = [t.detach().clone() for t in inputs]
        for t in inputs:
            self.assertFalse(t.is_contiguous())

        def batches():
            self.assertTrue(torch.is_inference_mode_enabled())
            yield rows[:3]
            yield rows[3:5], mask[3:5]
            yield rows[5:], mask[5:]

        with torch.autocast(DEVICE.type):
            result = compact_gated_mlp(*weights, batches(), KEEP, policy=POLICY)
            self.assertTrue(torch.is_autocast_enabled(DEVICE.type))
        plain = self.compact()
        self.assertEqual(result.calibration.valid_rows, 8)
        close(result.down, plain.down)
        close(result.fit.raw_loss, plain.fit.raw_loss)
        close(result(self.fresh), plain(self.fresh))
        for t in (result.gate, result.up, result.down):
            self.assertFalse(t.requires_grad)
        for t, original in zip(inputs, before, strict=True):
            self.assertIsNone(t.grad)
            torch.testing.assert_close(t, original, equal_nan=True)

    def test_bad_or_mismatched_ids_fail_before_calibration(self):
        def unused():
            self.fail("consumed calibration for an invalid selection")
            yield self.rows

        for ids in ((), (3, 3), (-1,), (8,), (True,), (1.0,)):
            for field in ("retained", "up_retained"):
                with self.subTest(ids=ids, field=field), self.assertRaises((ValueError, TypeError)):
                    self.compact(batches=unused(), **{field: ids})
        with self.assertRaisesRegex(ValueError, "same channel"):
            self.compact(batches=unused(), up_retained=(0, 3, 4, 7))

    def test_bad_projection_shapes_and_precision(self):
        for change in (
            dict(gate=self.gate[0]), dict(up=self.up[:-1]), dict(down=self.down.T),
            dict(gate=self.gate[:0], up=self.up[:0], down=self.down[:, :0]),
            dict(gate=self.gate.float()), dict(up=self.up.float()), dict(down=self.down.float()),
            dict(policy=POLICY._replace(dtype=torch.float32)),
        ):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                self.compact(**change)
        with self.assertRaises(TypeError):
            self.compact(up=None)

    def test_invalid_rows_masks_and_empty_effective_input(self):
        x = self.rows
        for batches in (
            (), (x[:0],), (x[0],), (x[:, :3],), (x.float(),),
            ((x, x[:, 0]),), ((x, torch.ones(7, dtype=torch.bool, device=DEVICE)),),
            ((x, torch.zeros(8, dtype=torch.bool, device=DEVICE)),),
        ):
            with self.assertRaises(ValueError):
                self.compact(batches=batches)
        result = self.compact()
        for bad in (x[:, :3], x.float()):
            with self.assertRaises(ValueError):
                result(bad)

    def test_nonfinite_valid_data_and_singular_moment_are_rejected(self):
        bad = self.rows.clone()
        bad[1, 0] = math.inf
        for change in (dict(gate=bad), dict(up=bad), dict(down=bad.T), dict(batches=(bad,))):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                self.compact(**change)
        with self.assertRaises(ValueError):
            self.compact(batches=(self.rows[:2],))

    def test_device_mismatch_and_unavailable_cuda_never_fall_back(self):
        other = torch.empty((8, 4), dtype=torch.float64, device="meta")
        mask = torch.empty(8, dtype=torch.bool, device="meta")
        for change in (dict(gate=other), dict(up=other), dict(down=other.T),
                       dict(batches=(other,)), dict(batches=((self.rows, mask),))):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                self.compact(**change)
        with self.assertRaises(ValueError):
            self.compact(policy=POLICY._replace(stage_from_cpu=True))
        with patch("torch.cuda.device_count", return_value=0), self.assertRaises(RuntimeError):
            self.compact(policy=POLICY._replace(device="cuda:0"))
