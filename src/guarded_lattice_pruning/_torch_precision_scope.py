"""Scope the FP32 settings used by dense optimizer comparisons."""

from contextlib import contextmanager
from threading import RLock


# Autocast is thread-local, but matmul precision is process-wide. Serialize
# our own scopes. Other users of these global flags must also avoid racing us.
_lock = RLock()


@contextmanager
def audited_precision(device):
    """Run on the selected backend with IEEE matmul and no ambient autocast."""
    import torch

    backend = {"cpu": "mkldnn", "cuda": "cuda"}[device.type]
    matmul = getattr(torch.backends, backend).matmul
    key = f"{backend}.matmul"
    with _lock, torch.autocast(device.type, enabled=False):
        # PyTorch 2.16's public getter resolves inherited settings. Save the
        # raw setting so restoring it does not pin an inherited TF32 mode.
        # Do not mix the legacy allow_tf32 API with per-operator settings.
        snapshot = getattr(torch.backends, "_get_fp32_precision_state", None)
        if snapshot is None:
            raise RuntimeError("cannot save the original PyTorch matmul precision")
        previous = snapshot(key)[key]
        try:
            matmul.fp32_precision = "ieee"
            yield
        finally:
            matmul.fp32_precision = previous
