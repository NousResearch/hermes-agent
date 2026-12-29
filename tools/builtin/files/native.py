"""In-process write primitives for the local POSIX backend.

``write_file`` asked the backend shell three questions per write (pre-write probe, atomic write,
sha256 verification): three ``bash`` spawns, ~100 ms on a warm host before any real work.  On the
local POSIX backend the file is on this host, so ``ShellFileOperations`` answers them here instead,
under the same gate as the native read path (``_native_read_enabled``; ``HERMES_NATIVE_FILE_READ=0``
turns both off).  Semantics mirror the shell scripts they replace; anything they cannot answer
(a FIFO, a device, an unexpected error) returns None and the caller takes the shell path.
"""
import contextlib
import hashlib
import os
import secrets
import stat
import subprocess
from typing import Optional

_UTF8_BOM = b"\xef\xbb\xbf"
# What both write lanes say after a directory or non-regular target's path.
DIRECTORY_TARGET_ERROR = "is a directory, not a file. Pass the path of a file inside it."
NON_REGULAR_TARGET_ERROR = "is not a regular file (FIFO, socket, or device). Refusing to replace it."


def _open_regular(path: str) -> Optional[int]:
    """fd of ``path`` when it is a regular file; None when missing; raises ``_NotRegular`` otherwise.
    Stat first so a live FIFO writer is never woken and hit with EPIPE by an O_NONBLOCK open+close,
    then confirm with fstat on the open fd so a swapped-in FIFO still never blocks this thread."""
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            raise _NotRegular(path)
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise _NotRegular(path)
    return fd


class _NotRegular(OSError):
    pass


def probe(path: str, want_text: bool) -> Optional[tuple[bool, Optional[bytes]]]:
    """``(has_bom, body)`` for a write target: ``body`` is the whole file when ``want_text`` else its
    first 4 KB (the line-ending sample); ``(False, None)`` when missing or non-regular; None = ask the shell."""
    try:
        fd = _open_regular(path)
        if fd is None:
            return False, None
        with open(fd, "rb") as fh:
            data = fh.read() if want_text else fh.read(4096)
    except _NotRegular:
        return False, None
    except OSError:
        return None
    return data.startswith(_UTF8_BOM), data


def read_capped(path: str, limit: int) -> Optional[bytes]:
    """Read in a child: closing even a hard link here could release our SQLite locks."""
    if not os.path.isabs(path):
        return None
    try:
        st = os.stat(path)
        if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= limit:
            return None
        # One extra byte detects growth. Fall back to the backend on any size change.
        data = subprocess.check_output(
            ["/usr/bin/head", "-c", str(st.st_size + 1), "--", path],
            stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, env={"LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return data if len(data) == st.st_size else None


def atomic_write(path: str, data: bytes) -> Optional[str]:
    """Replace ``path`` with ``data`` atomically; None on success, else an error message.

    Same contract as the shell script: a symlink target is written through (the link survives),
    parent directories are created, the temp file lives in the target's directory so the rename is
    atomic, an existing target's mode is kept and a new one gets the umask default (``O_CREAT`` with
    0o666 applies the process umask itself), and the temp is removed on every failure.

    The temp holds its final mode before the first byte lands: an existing target's temp is created
    0o600 and ``fchmod``-ed to the target's mode, so a private file's new contents are never readable
    through a wider temp (the shell script's ``mktemp`` 0600 temp gave the same guarantee)."""
    target = os.path.realpath(path) if os.path.islink(path) else path
    parent = os.path.dirname(target) or "."
    try:
        try:
            st = os.stat(target)
        except FileNotFoundError:
            mode: Optional[int] = None
        else:
            if stat.S_ISDIR(st.st_mode):
                return f"{target} {DIRECTORY_TARGET_ERROR}"
            if not stat.S_ISREG(st.st_mode):
                return f"{target} {NON_REGULAR_TARGET_ERROR}"
            mode = stat.S_IMODE(st.st_mode)
        os.makedirs(parent, exist_ok=True)
        tmp = os.path.join(parent, f".hermes-tmp.{secrets.token_hex(6)}")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
                     0o666 if mode is None else 0o600)
    except OSError as e:
        return f"{e.strerror or e}: {e.filename or target}"
    try:
        if mode is not None:
            try:
                os.fchmod(fd, mode)  # before any content: the bytes never sit in a wider file
            except OSError:
                pass  # best effort, as in the shell script (the temp then stays 0o600)
        with open(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, target)
    except OSError as e:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        return f"{e.strerror or e}: {e.filename or target}"
    return None


def sha256_of(path: str) -> Optional[str]:
    """Hex sha256 of the regular file at ``path``; None when it cannot be read natively."""
    try:
        fd = _open_regular(path)
        if fd is None:
            return None
        digest = hashlib.sha256()
        with open(fd, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


__all__ = ["DIRECTORY_TARGET_ERROR", "NON_REGULAR_TARGET_ERROR", "atomic_write", "probe", "read_capped", "sha256_of"]
