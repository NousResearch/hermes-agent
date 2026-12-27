"""Filesystem type of a mounted device, for callers deciding whether its timestamps can be trusted.

Uncached on purpose: an unmount and a new mount can reuse a ``st_dev``, so the caller owns the
lifetime of any answer it keeps. No subprocesses and no environment input.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys

_MOUNTINFO = "/proc/self/mountinfo"


class _DarwinStatfs(ctypes.Structure):
    """``struct statfs`` with 64-bit inodes (<sys/mount.h>, MFSTYPENAMELEN 16, MAXPATHLEN 1024)."""
    _fields_ = [
        ("f_bsize", ctypes.c_uint32), ("f_iosize", ctypes.c_int32),
        ("f_blocks", ctypes.c_uint64), ("f_bfree", ctypes.c_uint64), ("f_bavail", ctypes.c_uint64),
        ("f_files", ctypes.c_uint64), ("f_ffree", ctypes.c_uint64),
        ("f_fsid", ctypes.c_int32 * 2), ("f_owner", ctypes.c_uint32), ("f_type", ctypes.c_uint32),
        ("f_flags", ctypes.c_uint32), ("f_fssubtype", ctypes.c_uint32),
        ("f_fstypename", ctypes.c_char * 16), ("f_mntonname", ctypes.c_char * 1024),
        ("f_mntfromname", ctypes.c_char * 1024), ("f_flags_ext", ctypes.c_uint32),
        ("f_reserved", ctypes.c_uint32 * 7),
    ]


def filesystem_type(path: str, st_dev: int) -> str | None:
    """Kernel name of the filesystem holding *path* (whose ``os.stat`` reported *st_dev*), lowercase:
    ``ext4``, ``vfat``, ``nfs4``, ``fuse.sshfs``, ``apfs`` and so on. ``None`` when this host cannot
    tell: an unsupported OS, an unreadable mount table, or a device the table does not list (a
    nested btrfs subvolume, a non-directory on an overlay spanning filesystems)."""
    if sys.platform.startswith("linux"):
        try:
            with open(_MOUNTINFO, encoding="utf-8", errors="replace") as fh:
                table = fh.read()
        except OSError:
            return None
        return fs_type_from_mountinfo(table, os.major(st_dev), os.minor(st_dev))
    if sys.platform == "darwin":
        return _darwin_fs_type(path)
    return None


def fs_type_from_mountinfo(table: str, major: int, minor: int) -> str | None:
    """The filesystem type of the first ``/proc/self/mountinfo`` line for device *major*:*minor*.
    Line shape (proc(5)): ``id parent major:minor root mountpoint options [optional...] - type source super``;
    bind mounts of one device share its type."""
    device = f"{major}:{minor}"
    for line in table.splitlines():
        head, sep, tail = line.partition(" - ")
        fields = head.split()
        if sep and len(fields) >= 3 and fields[2] == device and (fs_type := tail.split(" ", 1)[0]):
            return fs_type.lower()
    return None


def _darwin_fs_type(path: str) -> str | None:
    """``statfs(2)``'s ``f_fstypename`` (64-bit inode layout, the only one on arm64)."""
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    try:
        statfs = libc["statfs$INODE64"]  # x86_64: plain `statfs` is the legacy 32-bit-inode layout
    except AttributeError:
        statfs = libc.statfs
    statfs.argtypes = [ctypes.c_char_p, ctypes.POINTER(_DarwinStatfs)]
    statfs.restype = ctypes.c_int
    buf = _DarwinStatfs()
    if statfs(os.fsencode(path), ctypes.byref(buf)) != 0:
        return None
    return buf.f_fstypename.decode("ascii", "replace").lower() or None
