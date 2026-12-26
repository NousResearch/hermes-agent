"""Copy a live SQLite database, and the commits its write-ahead log still holds, out of a file backend.

In WAL mode a commit lives in ``<db>-wal`` until a checkpoint moves it into the main file. The main
file alone therefore reads as an older database, or as an empty one when nothing was checkpointed yet.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

from agent.file_safety import get_read_block_error
from tools.builtin.files.models import ReadResult
from tools.builtin.files.operations import ShellFileOperations, _strip_terminal_fence_leaks

_ATTEMPTS = 3


@dataclass(frozen=True)
class SqliteSnapshot:
    """``database`` is the main file's read (its error included); ``missing`` says why the WAL's commits
    are not in ``wal``, or is empty when the copy is complete."""

    database: ReadResult
    wal: bytes = b""
    missing: str = ""


def _wal_path(file_ops: ShellFileOperations, path: str) -> str:
    """The log SQLite uses for *path*: it sits beside the real file, not beside a symlink to it. Host
    paths arrive resolved; a sandbox's arrive as the model wrote them."""
    arg = file_ops._escape_shell_arg(path)
    link = file_ops._exec(f"if [ -L {arg} ]; then readlink -f {arg} 2>/dev/null || realpath {arg} 2>/dev/null; fi")
    return f"{_strip_terminal_fence_leaks(link.stdout).strip() or path}-wal"


def _in_wal_mode(file_ops: ShellFileOperations, path: str) -> bool:
    """Byte 18 of the header, the file format write version, is 2 for WAL and 1 for a rollback journal."""
    return (file_ops._sample_file_bytes(path, 19) or b"")[18:] == b"\x02"


def _fingerprint(file_ops: ShellFileOperations, path: str, wal_path: str) -> str:
    """Changes when a checkpoint writes the main file, or the log starts over (its header gets new salts).
    Empty when the backend has no ``cksum``."""
    main, wal = file_ops._escape_shell_arg(path), file_ops._escape_shell_arg(wal_path)
    result = file_ops._exec(f"{{ cksum < {main}; [ -f {wal} ] && head -c 32 {wal} | cksum; }} 2>/dev/null")
    return _strip_terminal_fence_leaks(result.stdout).strip()


def read_sqlite_snapshot(file_ops: ShellFileOperations, path: str, max_bytes: int) -> SqliteSnapshot:
    """Copy *path* and its WAL as one consistent pair, without opening the live database.

    The two files are read one after the other. New commits only append to the log, which is harmless.
    A checkpoint in between is not: it can leave an old main copy beside a log that already dropped the
    commits that copy lacks. So a pair counts only if neither happened while it was read."""
    path = file_ops._expand_path(path)
    # read_file_bytes refuses a file that is too large or could block; ask before anything else opens it.
    size, status = file_ops._probe_regular_file(path)
    if status != "ok" or size > max_bytes or not _in_wal_mode(file_ops, path):
        return SqliteSnapshot(file_ops.read_file_bytes(path, max_bytes=max_bytes))
    wal_path = _wal_path(file_ops, path)
    if get_read_block_error(wal_path):
        return SqliteSnapshot(file_ops.read_file_bytes(path, max_bytes=max_bytes), missing="reading it is not allowed")
    for _ in range(_ATTEMPTS):
        before = _fingerprint(file_ops, path, wal_path)
        database = file_ops.read_file_bytes(path, max_bytes=max_bytes)
        if not before:
            return SqliteSnapshot(database, missing="cksum is not available to check the copy")
        if database.error:
            return SqliteSnapshot(database)
        wal = file_ops.read_file_bytes(wal_path, max_bytes=max_bytes)
        if wal.error and not wal.not_found:
            return SqliteSnapshot(database, missing=wal.error)
        if _fingerprint(file_ops, path, wal_path) == before:
            return SqliteSnapshot(database, wal=base64.b64decode(wal.base64_content or ""))
    # The main copy may hold half a checkpoint: no part of it can be trusted without its log.
    return SqliteSnapshot(ReadResult(error="the database is being written too fast to copy consistently"))
