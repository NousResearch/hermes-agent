"""Atomic no-replace file publishing primitives (hard-link / renameat2 / renamex_np)."""
from __future__ import annotations

import ctypes
import errno
import os
import sys

from hermes_platform.host import machine_name

_IS_WINDOWS = os.name == "nt"
_HARDLINK_UNSUPPORTED_ERRNOS = frozenset({
    errno.EPERM, errno.EOPNOTSUPP, errno.ENOTSUP, errno.ENOSYS,
})
_LINUX_SYS_RENAMEAT2 = {
    "x86_64": 316,
    "amd64": 316,
    "aarch64": 276,
    "arm64": 276,
    "riscv64": 276,
    "i386": 353,
    "i686": 353,
    "armv7l": 382,
    "ppc64": 357,
    "ppc64le": 357,
    "s390x": 347,
}


def rename_noreplace(src: str, dst: str) -> bool:
    """Atomically move *src* onto *dst* only if *dst* does not exist; return False on EEXIST."""
    src_b = os.fsencode(src)
    dst_b = os.fsencode(dst)
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        fn = getattr(libc, "renameat2", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            fn.restype = ctypes.c_int
            ctypes.set_errno(0)
            rc = fn(-100, src_b, -100, dst_b, 1)
        else:
            syscall = getattr(libc, "syscall", None)
            arch = machine_name()
            if arch in ("x86_64", "amd64") and sys.maxsize <= 2**32:
                arch = "i386"
            sys_nr = _LINUX_SYS_RENAMEAT2.get(arch)
            if syscall is None or sys_nr is None:
                raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS), src, None, dst)
            syscall.argtypes = [
                ctypes.c_long, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint,
            ]
            syscall.restype = ctypes.c_long
            ctypes.set_errno(0)
            rc = syscall(sys_nr, -100, src_b, -100, dst_b, 1)
    elif sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        fn = getattr(libc, "renamex_np", None)
        if fn is None:
            raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS), src, None, dst)
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        ctypes.set_errno(0)
        rc = fn(src_b, dst_b, 4)
    else:
        raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS), src, None, dst)
    if rc == 0:
        return True
    err = ctypes.get_errno()
    if err == errno.EEXIST:
        return False
    raise OSError(err, os.strerror(err), src, None, dst)


def publish_file_exclusive(tmp_path: str, dest: str) -> bool:
    """Publish staged *tmp_path* to *dest* only if *dest* does not yet exist; return whether created."""
    try:
        if _IS_WINDOWS:
            os.rename(tmp_path, dest)
            return True
        try:
            os.link(tmp_path, dest)
            return True
        except OSError as exc:
            if exc.errno not in _HARDLINK_UNSUPPORTED_ERRNOS:
                raise
            return rename_noreplace(tmp_path, dest)
    except FileExistsError:
        return False
