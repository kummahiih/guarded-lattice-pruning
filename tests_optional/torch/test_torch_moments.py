"""Use GLP_TEST_DEVICE=cuda:0 to repeat on an approved CUDA target."""

import os
import unittest
from fractions import Fraction
from unittest.mock import patch

import torch

from guarded_lattice_pruning.gpu_memory import MemoryPolicy
from guarded_lattice_pruning.torch_backend import TorchPolicy, calibration_moment


DEVICE = torch.device(os.environ.get("GLP_TEST_DEVICE", "cpu"))
POLICY = TorchPolicy(str(DEVICE), MemoryPolicy(free_gpu_bytes=1 << 30), chunk_rows=2)


def tensor(values, dtype=torch.float64, **options):
    return torch.tensor(values, dtype=dtype, device=DEVICE, **options)


class TorchMomentTests(unittest.TestCase):
    def check_fixture(self, rows, gram, count):
        expected = tensor([[float(Fraction(x, count)) for x in row] for row in gram])
        x = tensor(rows, requires_grad=True)
        pad = tensor([[float("nan")] * x.size(1), [float("inf")] * x.size(1)])
        padded = torch.cat((x[1:3], pad[:1], x[3:4]))
        mask = tensor([True, True, False, True], torch.bool)
        batches = (x[:1], (pad, tensor([False, False], torch.bool)), (padded, mask), x[4:])
        for stream in ((x,), iter(batches)):
            with self.subTest(stream=type(stream).__name__):
                result = calibration_moment(stream, policy=POLICY, damping=0.25)
                torch.testing.assert_close(result.raw, expected, rtol=1e-9, atol=1e-11)
                self.assertEqual(result.damping, 0.25)
                self.assertFalse(result.raw.requires_grad)
                self.assertIsNone(result.raw.grad_fn)
                self.assertEqual(result.raw.device, DEVICE)
                self.assertEqual(result.audit.device, DEVICE)
                self.assertEqual(result.audit.dtype, torch.float64)
                self.assertEqual(result.audit.valid_rows, count)
                self.assertEqual(result.audit.plan.chunk_rows, 2)
                self.assertEqual(result.audit.transfer_bytes, 0)
        self.assertIsNone(x.grad)
        torch.testing.assert_close(x, tensor(rows))
        torch.testing.assert_close(padded[2], pad[0], equal_nan=True)
        torch.testing.assert_close(mask, tensor([True, True, False, True], torch.bool))

    def test_fixture_d(self):
        rows = ((1, 0, 2),) * 2 + ((1, 0, 1), (1, 0, 0)) + ((0, 1, 0),) * 3
        self.check_fixture(rows, ((4, 0, 5), (0, 3, 0), (5, 0, 9)), 7)

    def test_fixture_e(self):
        rows = (
            (2, 2, 0, 0, 0), (1, 1, 1, 0, 0), (1, 0, 1, 0, 0), (0, 3, 3, 0, 0),
            (0, 1, 1, 0, 0), (0, 1, 1, 0, 0),
            (0, 0, 1, 0, 0), (0, 0, 1, 0, 0), (0, 0, 1, 0, 0),
            (0, 0, 0, 4, 4), (0, 0, 0, 2, 2), (0, 0, 0, 2, 2),
            (0, 0, 0, 0, 2), (0, 0, 0, 0, 2),
        )
        gram = (
            (6, 5, 2, 0, 0), (5, 16, 12, 0, 0), (2, 12, 16, 0, 0),
            (0, 0, 0, 24, 24), (0, 0, 0, 24, 32),
        )
        self.check_fixture(rows, gram, 14)

    def test_one_shot_stream_reuses_its_buffer(self):
        buffer = tensor([[1, 2]])

        def batches():
            self.assertTrue(torch.is_inference_mode_enabled())
            yield buffer
            buffer.zero_()
            yield buffer

        result = calibration_moment(batches(), policy=POLICY)
        torch.testing.assert_close(result.raw, tensor([[0.5, 1], [1, 2]]))
        self.assertEqual(result.damping, 0)
        self.assertEqual(result.audit.valid_rows, 2)

    def test_explicit_cpu_staging_and_fp64_product_under_autocast(self):
        # 4097 squared cannot be represented exactly in FP32.
        rows = torch.tensor([[4097, 5], [2, 6], [0, 7]], dtype=torch.float32, device="cpu").T
        self.assertFalse(rows.is_contiguous())
        mask = torch.tensor([True, False], device="cpu")
        staging = DEVICE.type == "cuda"
        policy = POLICY._replace(stage_from_cpu=staging)
        if staging:
            with self.assertRaises(ValueError):
                calibration_moment([(rows, mask)], policy=POLICY)
        with torch.autocast(DEVICE.type):
            result = calibration_moment([(rows, mask)], policy=policy)
            self.assertTrue(torch.is_autocast_enabled(DEVICE.type))
        expected = tensor([[4097**2, 8194, 0], [8194, 4, 0], [0, 0, 0]])
        torch.testing.assert_close(result.raw, expected, rtol=0, atol=0)
        self.assertEqual(result.audit.converted_rows, 2)
        self.assertEqual(result.audit.transfer_bytes, 2 * (3 * 8 + 1) if staging else 0)
        self.assertEqual(rows.tolist(), [[4097, 2, 0], [5, 6, 7]])
        self.assertEqual(mask.tolist(), [True, False])

    def test_empty_effective_input(self):
        rows = tensor([[1, 2]])
        for stream in ((), (rows[:0],), ((rows, tensor([False], torch.bool)),)):
            with self.assertRaises(ValueError):
                calibration_moment(stream, policy=POLICY)

    def test_invalid_shapes_and_width_changes(self):
        rows = tensor([[1, 2]])
        for stream in (
            (rows[0],), (rows[:, :0],), (rows, rows[:, :1]),
            ((rows, tensor([True, False], torch.bool)),),
            ((rows, tensor([[True]], torch.bool)),),
            ((rows, tensor([1])),),
        ):
            with self.assertRaises(ValueError):
                calibration_moment(stream, policy=POLICY)

    def test_nonfinite_valid_rows_and_product_overflow(self):
        for x in (float("nan"), float("inf"), -float("inf"), 1e308):
            with self.subTest(x=x), self.assertRaises(ValueError):
                calibration_moment([tensor([[1]]), tensor([[x]])], policy=POLICY)

    def test_invalid_damping(self):
        for value in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                calibration_moment([tensor([[1]])], policy=POLICY, damping=value)
        with self.assertRaises(TypeError):
            calibration_moment([tensor([[1]])], policy=POLICY, damping=True)

    def test_unsupported_precision(self):
        with self.assertRaises(ValueError):
            calibration_moment([tensor([[1]])], policy=POLICY._replace(dtype=torch.float32))
        with self.assertRaises(ValueError):
            calibration_moment([tensor([[1]], torch.float16)], policy=POLICY)

    def test_mismatched_devices(self):
        other = torch.empty((1, 2), dtype=torch.float64, device="meta")
        mask = torch.empty(1, dtype=torch.bool, device="meta")
        for stream in ((other,), ((tensor([[1, 2]]), mask),)):
            with self.assertRaises(ValueError):
                calibration_moment(stream, policy=POLICY)

    def test_missing_cuda_has_no_cpu_fallback(self):
        rows = torch.tensor([[1.0]], device="cpu")
        with self.assertRaises(ValueError):
            calibration_moment([rows], policy=POLICY._replace(device="cuda"))
        policy = POLICY._replace(device="cuda:0", stage_from_cpu=True)
        with patch("torch.cuda.device_count", return_value=0), self.assertRaises(RuntimeError):
            calibration_moment([rows], policy=policy)

    def test_cap_fails_before_allocation_or_conversion(self):
        rows = tensor([[1, 2]], torch.float32)
        memory = POLICY.memory._replace(host_cap_bytes=1, gpu_cap_bytes=1)
        with (
            patch("torch.zeros") as zeros,
            patch("torch.empty") as empty,
            patch.object(torch.Tensor, "to") as convert,
            self.assertRaises(MemoryError),
        ):
            calibration_moment([rows], policy=POLICY._replace(memory=memory))
        zeros.assert_not_called()
        empty.assert_not_called()
        convert.assert_not_called()

    def test_tight_cap_shrinks_tile_without_dropping_rows(self):
        rows = tensor([[1, 0], [0, 2], [1, 1]])
        one = calibration_moment([rows], policy=POLICY._replace(chunk_rows=1))
        plan = one.audit.plan
        limits = POLICY.memory._replace(
            host_cap_bytes=plan.host_bytes, gpu_cap_bytes=plan.total_gpu_bytes,
        )
        result = calibration_moment([rows], policy=POLICY._replace(memory=limits))
        self.assertEqual(result.audit.plan.chunk_rows, 1)
        self.assertEqual(result.audit.valid_rows, 3)
        torch.testing.assert_close(result.raw, tensor([[2, 1], [1, 5]]) / 3)
