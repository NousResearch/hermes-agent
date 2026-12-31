"""Filesystem type of a mounted device, for callers deciding whether its timestamps can be trusted, and
whether a path is itself a mount.

Uncached on purpose: an unmount and a new mount can reuse a ``st_dev``, so a caller that keeps an
answer must drop it when :class:`MountTableWatch` reports a change. No subprocesses and no
environment input.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import functools
import os
import select
import sys
import threading
import weakref

_MOUNTINFO = "/proc/self/mountinfo"


class MountTableWatch:
    """The kernel's own "this process's mount table changed" signal, for callers that keep answers
    derived from it. proc(5): an open ``/proc/self/mountinfo`` raises POLLPRI on every mount and
    unmount, and the poll that reports it also consumes it. No I/O until the first call.

    ``generation()`` polls without blocking and returns a counter that moves on every reported
    change, on the first call and after a fork. ``None`` means no signal is available (not Linux,
    ``/proc`` unreadable, a failed poll): nothing derived from the table may be reused."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._fork_reset = False
        self._pid: int | None = None
        self._fd: int | None = None
        self._poller = None
        self._generation = 0

    def generation(self) -> int | None:
        if not self._fork_reset:
            self._install_fork_reset()  # before the first acquisition: every holder implies the hook
        with self._lock:
            if self._pid != os.getpid():
                self._reopen()
            if self._poller is None:
                return None
            try:
                changed = self._poller.poll(0)
            except OSError:
                self._pid = None  # retry the open on the next call
                return None
            if changed:
                self._generation += 1
            return self._generation

    def _install_fork_reset(self) -> None:
        """A fork can copy the lock held by a thread that does not exist in the child; give the
        child a fresh one so its first call reaches the pid check and reopens. Racing first calls
        may both register: a second reset is harmless."""
        if hasattr(os, "register_at_fork"):  # Windows has no fork
            ref = weakref.ref(self)

            def reset() -> None:
                if (watch := ref()) is not None:
                    watch._lock = threading.Lock()

            os.register_at_fork(after_in_child=reset)
        self._fork_reset = True

    def _reopen(self) -> None:
        if self._fd is not None:
            os.close(self._fd)  # after a fork this is the child's own copy of the parent's fd
        self._fd = self._poller = None
        self._pid = os.getpid()
        self._generation += 1
        if not sys.platform.startswith("linux"):
            return
        try:
            self._fd = os.open(_MOUNTINFO, os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
            self._pid = None
            return
        self._poller = select.poll()
        self._poller.register(self._fd, select.POLLPRI | select.POLLERR)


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
    tell: an unsupported OS or a device the table does not list (a nested btrfs subvolume, a
    non-directory on an overlay spanning filesystems). Raises ``OSError`` when the mount table
    cannot be read: unreadable is not "unknown", and a caller must not keep it as an answer."""
    if sys.platform.startswith("linux"):
        with open(_MOUNTINFO, encoding="utf-8", errors="replace") as fh:
            table = fh.read()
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


def is_mount_point(path: str) -> bool:
    """Whether something is mounted at *path* itself, given with its links resolved. Also true for one file
    (``docker run -v f:/work/f``), which ``os.path.ismount`` misses when both sides share a device: the kernel
    neither renames nor replaces it. False when this host has no readable mount table (not Linux)."""
    name = os.fsencode(path)
    for char in b"\\ \t\n":  # as the kernel writes them there, the backslash first
        name = name.replace(bytes([char]), b"\\%03o" % char)
    try:
        with open(_MOUNTINFO, "rb") as mounts:
            return any(line.split()[4] == name for line in mounts)
    except OSError:
        return False


@functools.cache
def _darwin_statfs():
    """libc's ``statfs`` (64-bit inode layout, the only one on arm64), bound once per process: with
    no mount-change signal on macOS, callers resolve on every stat."""
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    try:
        statfs = libc["statfs$INODE64"]  # x86_64: plain `statfs` is the legacy 32-bit-inode layout
    except AttributeError:
        statfs = libc.statfs
    statfs.argtypes = [ctypes.c_char_p, ctypes.POINTER(_DarwinStatfs)]
    statfs.restype = ctypes.c_int
    return statfs


def _darwin_fs_type(path: str) -> str | None:
    """``statfs(2)``'s ``f_fstypename``."""
    buf = _DarwinStatfs()
    if _darwin_statfs()(os.fsencode(path), ctypes.byref(buf)) != 0:
        return None
    return buf.f_fstypename.decode("ascii", "replace").lower() or None
