"""Bounded reader for scripts the lifecycle guard scans, run as its own process.

``cron.lifecycle_guard`` runs this file as a script in a child process, so a read that stalls in
the kernel cannot hold the parent's SQLite registry lock, and the child's close cannot drop the
parent's POSIX locks. It imports only ``os``, ``stat`` and ``sys`` to keep the child's start-up
short. The result travels on stdout, never in the exit status: another thread of the parent (the
kanban dispatcher's zombie reaper) can collect the child first, and then the status reads as 0.

Output is one tag byte, then a payload:

- ``T`` + script bytes: text to scan.
- ``S``: nothing to scan (missing, unreadable, a directory, a compiled binary).
- ``U`` + a reason code: refuse. ``size`` is over the byte limit, ``special`` is a device, FIFO or
  socket, ``cloud`` is a FileProvider item that is not downloaded (dataless), see ``is_evicted``.

Every result ends with ``END`` (a NUL byte, which never occurs in a result: NULs are stripped from
script text). Anything else, including empty or cut-off output, means the read failed and the guard
fails closed.
"""

import os
import stat
import sys

TEXT, SKIP, UNSAFE, END = b"T", b"S", b"U", b"\0"
REASON_SIZE, REASON_SPECIAL, REASON_CLOUD = b"size", b"special", b"cloud"

# Bytes sniffed before reading a file in full.
BINARY_SNIFF_BYTES = 4096
BINARY_MAGICS = (
    b"\x7fELF",              # ELF: Linux/BSD executables and shared objects
    b"\xfe\xed\xfa\xce",     # Mach-O 32-bit
    b"\xfe\xed\xfa\xcf",     # Mach-O 64-bit
    b"\xce\xfa\xed\xfe",     # Mach-O 32-bit, byte-swapped
    b"\xcf\xfa\xed\xfe",     # Mach-O 64-bit, byte-swapped
    b"\xca\xfe\xba\xbe",     # Mach-O universal ("fat") binary
    b"MZ",                   # PE/COFF: Windows .exe/.dll
    b"!<arch>",              # static archive (.a)
    b"\x1f\x8b",             # gzip
    b"PK\x03\x04",           # zip (also .jar/.whl/.egg)
)
# Directory names directly under `Library` that mark a FileProvider-backed subtree: `Mobile
# Documents` is iCloud Drive; `CloudStorage` hosts third-party providers (Dropbox, OneDrive, Google
# Drive, ...).
CLOUD_PLACEHOLDER_MARKERS = frozenset({"Mobile Documents", "CloudStorage"})
# macOS sets this st_flags bit on a FileProvider item whose contents are not on disk (an evicted or
# never-downloaded placeholder). lstat() reports it without hydrating the item.
SF_DATALESS = getattr(stat, "SF_DATALESS", 0x40000000)
# Indirection so tests can fake flags without patching os.lstat for the whole process.
_lstat = os.lstat


def has_binary_magic(data: bytes) -> bool:
    """A compiled binary is never a shell script; a shebang always is."""
    if data.startswith(b"#!"):
        return False
    return data.startswith(BINARY_MAGICS)


def _cloud_root(parts: list) -> int:
    """Index of the first component below the FileProvider marker, or -1 outside one."""
    for i, part in enumerate(parts):
        if i and parts[i - 1] == "Library" and part in CLOUD_PLACEHOLDER_MARKERS:
            return i + 1
    return -1


def _cloud_parts(path: str) -> bool:
    return _cloud_root(os.path.normpath(path).split(os.sep)) >= 0


def on_cloud_path(path: str) -> bool:
    """Lexical or resolved FileProvider check; opening an evicted placeholder can hang (#88052)."""
    try:
        resolved = os.path.realpath(path)
    except (OSError, ValueError):
        resolved = path
    return _cloud_parts(path) or _cloud_parts(resolved)


def _dataless_below_root(path: str) -> bool:
    """True when any component of *path* below its FileProvider root is dataless, or cannot be
    checked. A missing leaf is False: the open below then reports nothing to scan."""
    parts = os.path.normpath(path).split(os.sep)
    root = _cloud_root(parts)
    if root < 0:
        return False
    for end in range(root + 1, len(parts) + 1):
        try:
            flags = getattr(_lstat(os.sep.join(parts[:end]) or os.sep), "st_flags", None)
        except FileNotFoundError:
            return False
        except (OSError, ValueError):
            return True
        if flags is None or flags & SF_DATALESS:
            # No st_flags (not macOS) means the state is unknown: fail closed as before.
            return True
    return False


def is_evicted(path: str) -> bool:
    """Whether a FileProvider *path* (lexical or resolved) is not fully on disk. Opening a dataless
    item can wait indefinitely for a download, so such a path is refused without being opened; a
    downloaded one is read like any local file. This runs in the reader child, under the parent's
    time limit, so a lookup that stalls on an unenumerated cloud directory fails closed."""
    try:
        resolved = os.path.realpath(path)
    except (OSError, ValueError):
        return True
    return _dataless_below_root(path) or _dataless_below_root(resolved)


def read_script(path: str, byte_limit: int) -> bytes:
    """Read *path* as one tagged result (see the module docstring)."""
    if on_cloud_path(path) and is_evicted(path):
        return UNSAFE + REASON_CLOUD
    try:
        # macOS can stall open() on protected directories even with O_NONBLOCK, and the parent's
        # directory check can be stale by now; the fstat below still catches a later swap.
        if os.path.isdir(path):
            return SKIP
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except (OSError, ValueError):
        # Unreadable, missing or over-long, or an embedded NUL (#77703): nothing to scan.
        return SKIP
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            # Directories are not scripts (`fpath=(~/.docker/completions ...)` in ~/.zshrc must not
            # block `source ~/.zshrc`, #86753). Devices, FIFOs and sockets fail closed.
            return SKIP if stat.S_ISDIR(metadata.st_mode) else UNSAFE + REASON_SPECIAL
        # Sniff a prefix first so a binary is skipped without reading the rest. Not keyed on a NUL
        # byte alone: bash runs a text script straight past one (#77927).
        data = os.read(descriptor, BINARY_SNIFF_BYTES)
        if has_binary_magic(data):
            return SKIP
        if metadata.st_size > byte_limit:
            return UNSAFE + REASON_SIZE
        while len(data) <= byte_limit:
            chunk = os.read(descriptor, byte_limit + 1 - len(data))
            if not chunk:
                break
            data += chunk
    except OSError:
        return SKIP
    finally:
        os.close(descriptor)
    if has_binary_magic(data):
        return SKIP
    # Size check before NUL stripping: stripping shrinks the buffer and would let an oversized file
    # slip under the limit.
    if len(data) > byte_limit:
        return UNSAFE + REASON_SIZE
    return TEXT + data.replace(b"\x00", b"")


if __name__ == "__main__":
    sys.stdout.buffer.write(read_script(sys.argv[1], int(sys.argv[2])) + END)
