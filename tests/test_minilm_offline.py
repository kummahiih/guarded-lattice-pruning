"""The irreversible network filter is exercised only in a fresh interpreter."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from guarded_lattice_pruning import _minilm_offline as offline


class OfflineTests(unittest.TestCase):
    def test_environment_is_an_allowlist(self):
        with patch.dict(os.environ, {"HF_TOKEN": "example", "HTTPS_PROXY": "example",
                                     "PYTHONPATH": "example", "OMP_NUM_THREADS": "20"}):
            home = Path("private")
            env = offline.environment(home)
            self.assertTrue(env.keys().isdisjoint({"HF_TOKEN", "HTTPS_PROXY", "PYTHONPATH"}))
            self.assertEqual(env["HOME"], str(home))
            self.assertEqual(env["HF_HOME"], str(home / "hub"))
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(env["USE_HUB_KERNELS"], "0")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(env["OMP_NUM_THREADS"], "1")
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "20")

    def test_missing_policy_support_blocks_launch(self):
        with patch.object(sys, "platform", "other"), self.assertRaises(RuntimeError):
            offline.deny_network()
        with patch.object(sys, "platform", "linux"), patch.object(
            offline.ct, "CDLL", side_effect=OSError
        ), self.assertRaisesRegex(RuntimeError, "libseccomp"):
            offline.deny_network()

    if sys.platform == "linux":
        def test_socket_creation_denied_across_exec(self):
            probe = """
import errno, socket
for domain in (socket.AF_INET, socket.AF_INET6):
    try:
        socket.socket(domain).close()
    except PermissionError as exc:
        if exc.errno != errno.EPERM:
            raise
    else:
        raise RuntimeError("network socket allowed")
a, b = socket.socketpair()
a.close()
b.close()
"""
            src = Path(__file__).resolve().parents[1] / "src"
            child = f"""
import ctypes, subprocess, sys
sys.path.insert(0, {str(src)!r})
from guarded_lattice_pruning._minilm_offline import deny_network
try:
    ctypes.CDLL('libseccomp.so.2')
except OSError:
    try:
        deny_network()
    except RuntimeError:
        sys.exit(0)  # No system library means the runner must refuse to start.
    raise RuntimeError("missing seccomp did not block execution")
deny_network()
exec({probe!r})
subprocess.run([sys.executable, "-IBS", "-c", {probe!r}], check=True)
"""
            with tempfile.TemporaryDirectory() as home:
                subprocess.run([sys.executable, "-IBS", "-c", child], check=True,
                               env=offline.environment(Path(home)), timeout=20)
