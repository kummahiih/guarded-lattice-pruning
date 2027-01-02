"""Device checks and a short, in-memory trace for the explicit CUDA tests."""

from collections import Counter
from contextlib import contextmanager

import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils._python_dispatch import TorchDispatchMode


CUDA = torch.device("cuda:0")


class DenseOps(TorchDispatchMode):
    """Observe actual operands and results, including intermediate factors."""

    watched = {
        "mm", "addmm", "addmm_", "bmm", "baddbmm_", "mv",
        "linalg_cholesky_ex", "linalg_solve_triangular",
    }

    def __init__(self, device):
        super().__init__()
        self.device = device
        self.counts = Counter()

    def _check(self, op, values):
        for value in values:
            if isinstance(value, torch.Tensor) and value.device != self.device:
                raise AssertionError(f"{op} used {value.device}, expected {self.device}")

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        op = func.overloadpacket.__name__
        kwargs = kwargs or {}
        if op not in self.watched:
            return func(*args, **kwargs)
        self._check(op, (*args, *kwargs.values()))
        result = func(*args, **kwargs)
        self._check(op, result if isinstance(result, tuple) else (result,))
        self.counts[args[0].dtype, op] += 1
        return result

    def require(self, dtype, *operations):
        for op in operations:
            if not self.counts[dtype, op]:
                raise AssertionError(f"missing {op} on {self.device} in {dtype}")


@contextmanager
def capture_cuda():
    """Count device activities separately from high-level ATen calls."""
    torch.cuda.synchronize(CUDA)
    stats = {}
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        stats["start_bytes"] = torch.cuda.memory_allocated(CUDA)
        torch.cuda.reset_peak_memory_stats(CUDA)
        yield stats
        torch.cuda.synchronize(CUDA)
        stats["peak_bytes"] = torch.cuda.max_memory_allocated(CUDA)
        stats["reserved_peak_bytes"] = torch.cuda.max_memory_reserved(CUDA)

    events = trace.events()
    activities = Counter(e.activity_type for e in events if e.device_index == CUDA.index)
    stats["kernels"] = activities["kernel"]
    stats["copies"] = activities["gpu_memcpy"]
    stats["sync_calls"] = sum("Synchronize" in e.name and e.name.startswith("cu") for e in events)
    if not all(stats[k] for k in ("kernels", "copies", "sync_calls")):
        raise AssertionError(f"incomplete CUDA activity trace (check CUPTI availability): {stats}")
    if not stats["start_bytes"] < stats["peak_bytes"] <= stats["reserved_peak_bytes"]:
        raise AssertionError(f"missing allocator peak: {stats}")
