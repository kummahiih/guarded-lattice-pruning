"""Restrictions for a fresh Linux inference child, before framework imports."""

import ctypes as ct
import errno
from pathlib import Path
import socket
import sys

from .framework_profile import _RUNTIME


def environment(home: Path) -> dict[str, str]:
    """Build the child environment from scratch. Supply a private temporary home."""
    return dict(_RUNTIME["environment"], HOME=str(home), HF_HOME=str(home / "hub"),
                TMPDIR=str(home), CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false",
                OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                RAYON_NUM_THREADS="1", PYTHONNOUSERSITE="1")


class _Comparison(ct.Structure):
    # libseccomp's struct scmp_arg_cmp
    _fields_ = [("arg", ct.c_uint), ("op", ct.c_int),
                ("datum_a", ct.c_uint64), ("datum_b", ct.c_uint64)]


def deny_network() -> None:
    """Deny non-Unix sockets and direct connects in a child and its descendants.

    Launch with closed inherited descriptors and ordinary stdio pipes. Never
    call in a host interpreter. Any failure must terminate the child.
    """
    if sys.platform != "linux":
        raise RuntimeError("offline MiniLM execution requires Linux and libseccomp")
    try:
        lib = ct.CDLL("libseccomp.so.2")
    except OSError as exc:
        raise RuntimeError("cannot enforce offline execution without libseccomp.so.2") from exc

    lib.seccomp_init.argtypes = [ct.c_uint32]
    lib.seccomp_init.restype = ct.c_void_p
    lib.seccomp_release.argtypes = [ct.c_void_p]
    lib.seccomp_release.restype = None
    lib.seccomp_attr_set.argtypes = [ct.c_void_p, ct.c_int, ct.c_uint32]
    lib.seccomp_syscall_resolve_name.argtypes = [ct.c_char_p]
    lib.seccomp_rule_add_array.argtypes = [
        ct.c_void_p, ct.c_uint32, ct.c_int, ct.c_uint, ct.POINTER(_Comparison),
    ]
    lib.seccomp_load.argtypes = [ct.c_void_p]

    def check(code):
        if code != 0:
            raise RuntimeError(f"offline seccomp policy failed ({code})")

    ctx = lib.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("cannot initialize offline seccomp policy")
    try:
        check(lib.seccomp_attr_set(ctx, 3, 1))  # SCMP_FLTATR_CTL_NNP
        check(lib.seccomp_attr_set(ctx, 4, 1))  # SCMP_FLTATR_CTL_TSYNC
        deny = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO
        nonlocal_family = _Comparison(0, 1, socket.AF_UNIX, 0)  # SCMP_CMP_NE
        for name in (b"socket", b"socketpair", b"connect", b"io_uring_setup"):
            number = lib.seccomp_syscall_resolve_name(name)
            if number < 0:
                raise RuntimeError("cannot resolve a required offline syscall")
            rule = ct.byref(nonlocal_family) if name.startswith(b"socket") else None
            check(lib.seccomp_rule_add_array(ctx, deny, number, int(rule is not None), rule))
        check(lib.seccomp_load(ctx))
    finally:
        lib.seccomp_release(ctx)
