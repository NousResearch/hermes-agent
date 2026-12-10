"""Bounded reader for scripts the lifecycle guard scans, run as its own process.

``cron.lifecycle_guard`` runs this file as a script in a child process, so a read that stalls in
the kernel cannot hold the parent's SQLite registry lock, and the child's close cannot drop the
parent's POSIX locks. It imports only ``os``, ``stat`` and ``sys`` to keep the child's start-up
short. The result travels on stdout, never in the exit status: another thread of the parent (the
kanban dispatcher's zombie reaper) can collect the child first, and then the status reads as 0.

Output is one tag byte, then a payload:

- ``T`` + script bytes: text to scan.
- ``S``: nothing to scan (missing, unreadable, a directory, the null device, a compiled binary).
- ``U`` + a reason code: refuse. ``size`` is over the byte limit, ``special`` is another device, a
  FIFO or a socket, ``cloud`` is a FileProvider path.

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


def has_binary_magic(data: bytes) -> bool:
    """A compiled binary is never a shell script; a shebang always is."""
    if data.startswith(b"#!"):
        return False
    return data.startswith(BINARY_MAGICS)


def _cloud_parts(path: str) -> bool:
    parts = os.path.normpath(path).split(os.sep)
    return any(parts[i - 1] == "Library" and part in CLOUD_PLACEHOLDER_MARKERS for i, part in enumerate(parts) if i)


def on_cloud_path(path: str) -> bool:
    """Lexical or resolved FileProvider check; opening an evicted placeholder can hang (#88052)."""
    try:
        resolved = os.path.realpath(path)
    except (OSError, ValueError):
        resolved = path
    return _cloud_parts(path) or _cloud_parts(resolved)


def _is_null_device(metadata: os.stat_result) -> bool:
    """Whether *metadata* is ``os.devnull``: executing or sourcing it runs nothing."""
    try:
        return stat.S_ISCHR(metadata.st_mode) and os.path.samestat(metadata, os.stat(os.devnull))
    except OSError:
        return False


def _skip_binary(data: bytes, allow_nul_free_magic_text: bool) -> bool:
    """Bash runs NUL-free scripts even when a prefix like MZ looks binary."""
    return has_binary_magic(data) and (not allow_nul_free_magic_text or b"\x00" in data)


def read_script(path: str, byte_limit: int, *, allow_nul_free_magic_text: bool = False) -> bytes:
    """Read *path* as one tagged result (see the module docstring)."""
    if on_cloud_path(path):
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
            # block `source ~/.zshrc`, #86753), and the null device reads empty (`diff <(...)
            # /dev/null`). Other devices, FIFOs and sockets fail closed.
            return SKIP if stat.S_ISDIR(metadata.st_mode) or _is_null_device(metadata) else UNSAFE + REASON_SPECIAL
        # Sniff a prefix first so a binary is skipped without reading the rest. Not keyed on a NUL
        # byte alone: bash runs a text script straight past one (#77927).
        if byte_limit <= 0:
            return UNSAFE + REASON_SIZE  # A zero-byte read cannot prove EOF.
        data = os.read(descriptor, min(BINARY_SNIFF_BYTES, byte_limit))
        if _skip_binary(data, allow_nul_free_magic_text):
            return SKIP
        if metadata.st_size > byte_limit:
            return UNSAFE + REASON_SIZE
        while len(data) < byte_limit:
            chunk = os.read(descriptor, byte_limit - len(data))
            if not chunk:
                break
            data += chunk
    except OSError:
        return SKIP
    else:
        # A failed size recheck cannot prove EOF at the cap. Never read a sentinel byte.
        try:
            metadata = os.fstat(descriptor)
        except OSError:
            return UNSAFE + REASON_SIZE
    finally:
        os.close(descriptor)
    if _skip_binary(data, allow_nul_free_magic_text):
        return SKIP
    # Check before stripping NULs. A virtual file can report size zero with more bytes to come;
    # if we consumed the whole budget, only a matching size supports an exact fit.
    if metadata.st_size > byte_limit or (len(data) == byte_limit and metadata.st_size != byte_limit):
        return UNSAFE + REASON_SIZE
    return TEXT + data.replace(b"\x00", b"")


if __name__ == "__main__":
    result = read_script(
        sys.argv[1], int(sys.argv[2]), allow_nul_free_magic_text=sys.argv[3:] == ["--allow-nul-free-magic-text"],
    )
    sys.stdout.buffer.write(result + END)
