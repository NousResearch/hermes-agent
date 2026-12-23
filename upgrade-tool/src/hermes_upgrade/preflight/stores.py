"""Probe SQLite files without opening a SQLite connection or acquiring a byte-range lock.

SQLite unix VFS: F_GETLK asking for a write lock detects conflicting locks on the main file's
pending/reserved/shared bytes and the WAL dead-man switch (byte 128 of -shm). An idle rollback-
journal connection need not hold any lock: absence is one more signal, NOT proof of quiescence.
Windows probes for a sharing violation with OPEN_EXISTING and share mode zero instead.

v0.22.0:hermes_state_lockguard.py and v1.0.2:persistence/sqlite/_state/lockguard.py supplement
SQLite's process locks with OFD read locks on [0x40000002, 0x40000200) and shm [128,129).
F_GETLK sees a conflicting OFD lock (Linux l_pid=-1), but not this process's POSIX locks.
Closing *any* descriptor for an inode can release our own POSIX locks: if this interpreter
already has that file open we refuse rather than opening/closing another descriptor on it.
"""

import ctypes
import errno
import os
import stat
import struct
import sys
from collections.abc import Collection, Iterator
from pathlib import Path

from hermes_upgrade.engine.home import Installation, reserved
from hermes_upgrade.preflight.problem import Problem

_MAIN = ((0x40000000, 1), (0x40000001, 1), (0x40000002, 510))
_DMS = ((128, 1),)
_MAX_DEPTH = 6  # Number of directories below a home; board stores need three.


def query(fd: int, start: int, length: int) -> tuple[int, int]:
    """Return the kernel's (lock type, l_pid) for a hypothetical writer without taking any lock."""
    import fcntl

    # Copied from hermes-agent v0.22.0 hermes_state_lockguard.py:74-92; changes: GETLK reply and ABI padding.
    if struct.calcsize("P") != 8 or os.uname().machine.lower() not in {"x86_64", "arm64", "aarch64"}:
        raise OSError("unsupported struct flock ABI")
    darwin = sys.platform == "darwin"
    if not darwin and sys.platform not in {"linux", "android"}:
        raise OSError("unsupported struct flock ABI")
    layout = struct.Struct("@qqihh" if darwin else "@hhqqi0q")
    values = (
        (start, length, 0, fcntl.F_WRLCK, os.SEEK_SET)
        if darwin
        else (fcntl.F_WRLCK, os.SEEK_SET, start, length, 0)
    )
    reply = layout.unpack(fcntl.fcntl(fd, fcntl.F_GETLK, layout.pack(*values)))
    return (reply[3], reply[2]) if darwin else (reply[0], reply[4])


def _own_files() -> set[tuple[int, int]]:
    directory = Path("/dev/fd" if sys.platform == "darwin" else "/proc/self/fd")
    identities = set()
    for path in directory.iterdir():
        if path.name.isdecimal():
            try:
                info = os.fstat(int(path.name))
            except OSError as exc:
                if exc.errno == errno.EBADF:  # iterdir's own directory descriptor has closed.
                    continue
                raise
            identities.add((info.st_dev, info.st_ino))
    return identities


def _windows_open(path: Path) -> bool:
    from ctypes import wintypes as w

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, ctypes.c_void_p, w.DWORD, w.DWORD, w.HANDLE]
    kernel.CreateFileW.restype = w.HANDLE
    kernel.CloseHandle.argtypes = [w.HANDLE]
    handle = kernel.CreateFileW(str(path), 0x80000000, 0, None, 3, 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        error = ctypes.get_last_error()
        if error == 32:  # ERROR_SHARING_VIOLATION
            return True
        raise ctypes.WinError(error)
    if not kernel.CloseHandle(handle):
        raise ctypes.WinError(ctypes.get_last_error())
    return False


def _holders(path: Path, info: os.stat_result, ranges: tuple[tuple[int, int], ...]) -> set[int | None]:
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("not a regular file")
    if sys.platform == "win32":
        return {None} if _windows_open(path) else set()
    import fcntl

    if (info.st_dev, info.st_ino) in _own_files():
        raise ValueError("probe process already has an open descriptor")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not os.path.samestat(info, os.fstat(fd)):
            raise ValueError("file changed before lock query")
        found = set()
        for start, length in ranges:
            kind, pid = query(fd, start, length)
            if kind in {fcntl.F_RDLCK, fcntl.F_WRLCK}:
                found.add(pid)
            elif kind != fcntl.F_UNLCK:
                raise ValueError("unrecognized kernel lock type")
        return found
    finally:
        os.close(fd)


def _unknown(path: Path, exc: Exception) -> Problem:
    return Problem(
        "liveness-inconclusive",
        f"Verify that no process is using {path}: {exc}.",
        (str(path),),
        "--assume-stopped",
    )


def probe(db: Path) -> list[Problem]:
    """Report holders or uncertainty for the main file and existing -shm at the resolved database path."""
    try:
        main = db.resolve(strict=True)
    except OSError as exc:
        return [_unknown(db, exc)]
    problems = []
    for path, ranges in ((main, _MAIN), (Path(str(main) + "-shm"), _DMS)):
        try:
            try:
                info = path.lstat()
            except FileNotFoundError:
                if path != main:
                    continue
                raise
            for pid in sorted(_holders(path, info, ranges), key=lambda p: p or 0):
                owner = f"PID {pid}" if pid and pid > 0 else "a process with no reported PID"
                problems.append(
                    Problem(
                        "store-open", f"Close {path}, held open by {owner}.", (str(path),), "--assume-stopped"
                    )
                )
        except (OSError, ValueError, ImportError, AttributeError, struct.error) as exc:
            problems.append(_unknown(path, exc))
    return problems


def scan(installation: Installation, *, skip_unreadable_directories: bool = False,
         sealed: Collection[Path] = ()) -> Iterator[tuple[Path, list[Problem]]]:
    """Yield every store probe, or a traversal refusal, through six directory levels of each home."""
    for home in installation.homes:
        pending = [(home.path, 0, frozenset[Path]())]
        while pending:
            directory, depth, ancestors = pending.pop()
            try:
                ancestors = ancestors | {directory.resolve(strict=True)}
                paths = sorted(directory.iterdir())
            except OSError as exc:
                if isinstance(exc, PermissionError) and (
                        skip_unreadable_directories or any(directory.is_relative_to(s) for s in sealed)):
                    continue
                yield directory, [_unknown(directory, exc)]
                continue
            for path in paths:
                if (
                    reserved(path.name)
                    or path.name.casefold() == "installs"
                    or (depth == 0 and home.profile is None and path.name == "profiles")
                ):
                    continue
                try:
                    if path.is_symlink():
                        real = path.resolve()
                        if any(reserved(n) or n.casefold() == "installs" for n in real.parts):
                            continue
                    if path.suffix.casefold() in {".db", ".sqlite3"}:
                        yield path, probe(path)
                    elif depth < _MAX_DEPTH:
                        try:
                            mode = path.stat().st_mode
                        except FileNotFoundError:
                            if path.is_symlink():
                                continue
                            raise
                        if stat.S_ISDIR(mode) and path.resolve() not in ancestors:
                            pending.append((path, depth + 1, ancestors))
                except OSError as exc:
                    yield path, [_unknown(path, exc)]
