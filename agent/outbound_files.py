"""Outbound upload guard: which local bytes may leave the machine, and the identity they are pinned to.

The caller applies its own filesystem policy first (media delivery roots, task cwd). The rules here hold
under every root, operator-allowed ones included: credential names and stores, VCS and dependency trees,
``.gitignore`` / ``.hermesignore`` inside the chosen root, symlink containment, executable and
type-mismatch refusal, a high-confidence secret scan of small text files, and size caps. Each accepted
file is hashed in one bounded streaming pass; ``UploadFile.open`` reopens it only if it is still the
same inode with the same size and timestamps.
"""

from __future__ import annotations

import hashlib
import mimetypes
import os
import stat
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterator, NamedTuple, Optional

from agent.file_safety import (
    HOME_CREDENTIAL_DIRS, credential_locations, deny_key, deny_path_under, get_read_block_error, is_broad_root,
    is_credential_name, is_nt_namespace_path)
from agent.redact import redact_credential_shapes

MAX_FILES = 5000
MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_TOTAL_BYTES = 1024 * 1024 * 1024
_SECRET_SCAN_BYTES = 1024 * 1024
_CHUNK_BYTES = 1024 * 1024
_SNIFF_BYTES = 512

_IGNORE_FILES = (".gitignore", ".hermesignore")  # later file wins on conflict
_VCS_DIRS = frozenset({".git", ".hg", ".svn"})
_SKIP_DIRS = _VCS_DIRS | {"node_modules", "__pycache__", ".venv", "venv", ".hermes"}
_SKIP_FILES = frozenset({".ds_store", "thumbs.db"})
_CREDENTIAL_DIRS = tuple(tuple(d.split("/")) for d in HOME_CREDENTIAL_DIRS)
_OPEN_FLAGS = os.O_RDONLY | sum(getattr(os, f, 0) for f in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC", "O_BINARY"))

_MESSAGES = {
    "FILE_NOT_FOUND": "not found, or not a readable regular file",
    "FILE_NOT_ALLOWED": "a credential or protected path; it may not leave this machine",
    "FILE_EMPTY": "nothing to upload (an empty file, or every entry was excluded)",
    "FILE_TOO_LARGE": "over the per-file size limit",
    "TREE_TOO_LARGE": "over the file-count or total-size limit",
    "FILE_TYPE_NOT_ALLOWED": "an executable, or content that does not match its extension",
    "FILE_SECRET_DETECTED": "contains a credential; remove it or list the file in .hermesignore",
    "FILE_CHANGED": "changed after it was scanned; scan it again",
}

_SIGNATURES = (
    ("image/png", lambda h: h.startswith(b"\x89PNG\r\n\x1a\n")),
    ("image/jpeg", lambda h: h.startswith(b"\xff\xd8\xff")),
    ("image/gif", lambda h: h[:6] in (b"GIF87a", b"GIF89a")),
    ("image/webp", lambda h: h[:4] == b"RIFF" and h[8:12] == b"WEBP"),
    ("application/pdf", lambda h: b"%PDF-" in h),
    ("application/zip", lambda h: h[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")),
)
_SIGNED_TYPES = frozenset(mimetype for mimetype, _ in _SIGNATURES)
_MACHO_MAGIC = frozenset({b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe",
                          b"\xca\xfe\xba\xbe"})

class _Identity(NamedTuple):
    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int


class OutboundFileError(Exception):
    """A refused outbound upload. ``code`` is the stable reason; ``paths`` are the offending entries
    (root-relative for a tree, the caller's path for a root or single-file refusal)."""

    def __init__(self, code: str, paths: tuple[str, ...] = (), detail: str = ""):
        self.code, self.paths = code, tuple(paths)
        shown = ", ".join(self.paths[:10]) + (f" (+{len(self.paths) - 10} more)" if len(self.paths) > 10 else "")
        super().__init__(f"{code}: {shown + ' is ' if shown else ''}{detail or _MESSAGES.get(code, code)}")


def _identity(st: os.stat_result) -> _Identity:
    return _Identity(st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _open_source(path: str) -> int:
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        if os.path.realpath(path, strict=True) != path:
            raise OSError("Upload source changed")
        fd = os.open(path, _OPEN_FLAGS)
        try:
            if os.path.realpath(path, strict=True) != path or not os.path.samestat(os.stat(path), os.fstat(fd)):
                raise OSError("Upload source changed")
            return fd
        except BaseException:
            os.close(fd)
            raise
    root, *parents, name = Path(path).parts
    search = getattr(os, "O_PATH", getattr(os, "O_SEARCH", os.O_RDONLY))
    flags = search | os.O_DIRECTORY | os.O_NOFOLLOW
    directory = os.open(root, flags)
    try:
        for part in parents:
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        return os.open(name, _OPEN_FLAGS, dir_fd=directory)
    finally:
        os.close(directory)


def _open_nofollow(path: str) -> BinaryIO:
    fd = _open_source(path)
    try:
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


@dataclass(frozen=True)
class UploadFile:
    """One scanned file: root-relative POSIX ``path``, exact ``size``, lowercase ``sha256``, sniffed ``mimetype``."""

    path: str
    size: int
    sha256: str
    mimetype: str
    _source: str = field(repr=False, compare=False)
    _identity: _Identity = field(repr=False, compare=False)

    @contextmanager
    def open(self) -> Iterator[BinaryIO]:
        """The scanned bytes as a binary file, reopened without following a final symlink. Raises
        ``OutboundFileError("FILE_CHANGED")`` when the file is gone or no longer the scanned inode, size and
        timestamps (``st_ctime`` cannot be set back by the writer)."""
        try:
            handle = _open_nofollow(self._source)
        except OSError as exc:
            raise OutboundFileError("FILE_CHANGED", (self.path,)) from exc
        with handle:
            if _identity(os.fstat(handle.fileno())) != self._identity:
                raise OutboundFileError("FILE_CHANGED", (self.path,))
            yield handle


@dataclass(frozen=True)
class UploadScan:
    """Accepted files sorted by UTF-8 path bytes, and the excluded entries (files or whole directories)."""

    files: tuple[UploadFile, ...]
    skipped: tuple[str, ...]


def validate_outbound_upload_path(path: str | os.PathLike[str]) -> Path:
    """Resolved form of a local path the caller wants to send, else ``OutboundFileError``. Refuses NT-namespace
    spellings, credential names and VCS metadata (as given and as resolved), credential stores and Hermes
    read-denied paths. The caller's own root policy is not applied here."""
    raw = os.fspath(path)
    if not raw or "\0" in raw or is_nt_namespace_path(raw):
        raise OutboundFileError("FILE_NOT_ALLOWED", (raw,))
    try:
        resolved = os.path.realpath(os.path.expanduser(raw), strict=True)
    except (OSError, ValueError) as exc:
        raise OutboundFileError("FILE_NOT_FOUND", (raw,)) from exc
    if (_names_credential(Path(raw).parts) or _names_credential(Path(resolved).parts)
            or _in_credential_store(resolved, credential_locations()) or get_read_block_error(resolved)):
        raise OutboundFileError("FILE_NOT_ALLOWED", (raw,))
    return Path(resolved)


def scan_outbound_file(path: str | os.PathLike[str], max_file_bytes: int = MAX_FILE_BYTES) -> UploadScan:
    """Scan one file for upload. Its ``path`` is the basename the caller named (a symlink keeps its own name)."""
    resolved = validate_outbound_upload_path(path)
    upload = _read_verified(str(resolved), Path(os.fspath(path)).name or resolved.name, max_file_bytes)
    if upload.size == 0:
        raise OutboundFileError("FILE_EMPTY", (upload.path,))
    return UploadScan((upload,), ())


def scan_outbound_directory(root: str | os.PathLike[str], max_files: int = MAX_FILES,
                            max_file_bytes: int = MAX_FILE_BYTES,
                            max_total_bytes: int = MAX_TOTAL_BYTES) -> UploadScan:
    """Scan a tree for upload. Excluded entries are skipped and reported; a secret, an executable, a type
    mismatch, an unreadable or changing file, or any cap refuses the whole call."""
    resolved = validate_outbound_upload_path(root)
    if not resolved.is_dir():
        raise OutboundFileError("FILE_NOT_FOUND", (os.fspath(root),))
    if is_broad_root(str(resolved)):
        raise OutboundFileError("FILE_NOT_ALLOWED", (os.fspath(root),), "too broad to upload as a tree")
    walk = _Walk(str(resolved), *credential_locations())
    candidates, skipped = walk.collect(max_files)
    if not candidates:
        raise OutboundFileError("FILE_EMPTY", (os.fspath(root),))
    _raise_failures([("FILE_TOO_LARGE", rel) for rel, _, size in candidates if size > max_file_bytes])
    if sum(size for *_, size in candidates) > max_total_bytes:
        raise OutboundFileError("TREE_TOO_LARGE", (), f"over {max_total_bytes:,} bytes in total")
    files, failures = [], []
    for rel, source, _ in candidates:
        try:
            files.append(_read_verified(source, rel, max_file_bytes))
        except OutboundFileError as err:
            failures.append((err.code, rel))
    _raise_failures(failures)
    if sum(f.size for f in files) > max_total_bytes:
        raise OutboundFileError("TREE_TOO_LARGE", (), f"over {max_total_bytes:,} bytes in total")
    return UploadScan(tuple(sorted(files, key=lambda f: f.path.encode())), tuple(sorted(skipped)))


def _raise_failures(failures: list[tuple[str, str]]) -> None:
    """Raise the first failure's code with every path that failed the same way."""
    if failures:
        code = failures[0][0]
        raise OutboundFileError(code, tuple(rel for c, rel in failures if c == code))


def _names_credential(parts: tuple[str, ...]) -> bool:
    return bool(parts) and (is_credential_name(parts[-1]) or bool(_VCS_DIRS.intersection(parts))
                            or _has_credential_dir(parts))


def _has_credential_dir(parts: tuple[str, ...] | list[str]) -> bool:
    return any(tuple(parts[i:i + len(d)]) == d for d in _CREDENTIAL_DIRS for i in range(len(parts) - len(d) + 1))


def _in_credential_store(resolved: str, locations: tuple[frozenset[str], tuple[str, ...]]) -> bool:
    files, dirs = locations
    return deny_key(resolved) in files or any(deny_path_under(resolved, d) for d in dirs)


@dataclass(frozen=True)
class _Walk:
    root: str
    denied_files: frozenset[str]
    denied_dirs: tuple[str, ...]

    def collect(self, max_files: int) -> tuple[list[tuple[str, str, int]], list[str]]:
        picked: dict[str, tuple[str, int]] = {}
        aliases: list[tuple[str, str]] = []
        skipped: list[str] = []
        stack = [("", self.root, _load_ignores(self.root, "", ()))]
        while stack:
            rel_dir, abs_dir, ignores = stack.pop()
            try:
                entries = sorted(os.scandir(abs_dir), key=lambda e: e.name)
            except OSError:
                skipped.append(rel_dir.rstrip("/"))
                continue
            for entry in entries:
                rel = rel_dir + entry.name
                if entry.is_symlink():
                    if self._file_excluded(rel, entry.path) or _ignored(ignores, rel):
                        skipped.append(rel)
                    else:
                        aliases.append((rel, os.path.realpath(entry.path)))
                    continue
                if not self._included(entry, rel, ignores):
                    skipped.append(rel)
                elif entry.is_dir(follow_symlinks=False):
                    stack.append((rel + "/", entry.path, _load_ignores(entry.path, rel + "/", ignores)))
                else:
                    picked[entry.path] = (rel, entry.stat(follow_symlinks=False).st_size)
                if len(picked) > max_files:
                    raise OutboundFileError("TREE_TOO_LARGE", (), f"over {max_files:,} files")
        files = [(rel, source, size) for source, (rel, size) in picked.items()]
        for rel, target in aliases:
            if target in picked:
                files.append((rel, target, picked[target][1]))
            else:
                skipped.append(rel)
        if len(files) > max_files:
            raise OutboundFileError("TREE_TOO_LARGE", (), f"over {max_files:,} files")
        return files, skipped

    def _included(self, entry: os.DirEntry, rel: str, ignores: tuple) -> bool:
        if getattr(entry, "is_junction", lambda: False)():
            return False
        if entry.is_dir(follow_symlinks=False):
            excluded = entry.name in _SKIP_DIRS or _has_credential_dir(rel.split("/"))
            return not (excluded or self._denied(entry.path) or _ignored(ignores, rel + "/"))
        return entry.is_file(follow_symlinks=False) and not self._file_excluded(rel, entry.path) and not _ignored(ignores, rel)

    def _file_excluded(self, rel: str, path: str) -> bool:
        parts = rel.split("/")
        return (parts[-1].casefold() in _SKIP_FILES or is_credential_name(parts[-1])
                or bool(_SKIP_DIRS.intersection(parts[:-1])) or _has_credential_dir(parts[:-1])
                or self._denied(path))

    def _denied(self, path: str) -> bool:
        return _in_credential_store(path, (self.denied_files, self.denied_dirs))


def _load_ignores(abs_dir: str, rel_dir: str, inherited: tuple) -> tuple:
    """``inherited`` plus this directory's ignore rules as ``(rel_dir, spec)``; parents of the root never count."""
    lines = [line for name in _IGNORE_FILES for line in _read_ignore_lines(os.path.join(abs_dir, name))]
    if not lines:
        return inherited
    import pathspec

    return (*inherited, (rel_dir, pathspec.GitIgnoreSpec.from_lines(lines)))


def _read_ignore_lines(path: str) -> list[str]:
    try:
        with _open_nofollow(path) as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return []
            return handle.read(_SECRET_SCAN_BYTES).decode("utf-8", errors="replace").splitlines()
    except OSError:
        return []


def _ignored(ignores: tuple, rel: str) -> bool:
    """Git semantics: the deepest ignore file with a matching rule decides, and within it the last rule."""
    for base, spec in reversed(ignores):
        verdict = spec.check_file(rel[len(base):]).include
        if verdict is not None:
            return verdict
    return False


def _read_verified(source: str, rel: str, max_file_bytes: int) -> UploadFile:
    """Hash, sniff and secret-scan one file in a single bounded pass over one ``O_NOFOLLOW`` descriptor."""
    try:
        handle = _open_nofollow(source)
    except OSError as exc:
        raise OutboundFileError("FILE_NOT_FOUND", (rel,)) from exc
    with handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise OutboundFileError("FILE_NOT_FOUND", (rel,))
        _check_size(before.st_size, max_file_bytes, rel)
        first = handle.read(_CHUNK_BYTES)
        digest, size = hashlib.sha256(first), len(first)
        while chunk := handle.read(_CHUNK_BYTES):
            size += len(chunk)
            _check_size(size, max_file_bytes, rel)
            digest.update(chunk)
        after = os.fstat(handle.fileno())
    if _identity(after) != _identity(before) or size != after.st_size:
        raise OutboundFileError("FILE_CHANGED", (rel,))
    mimetype = _content_type(rel, first[:_SNIFF_BYTES])
    if size <= _SECRET_SCAN_BYTES and _has_secret(first):
        raise OutboundFileError("FILE_SECRET_DETECTED", (rel,))
    return UploadFile(rel, size, digest.hexdigest(), mimetype, source, _identity(after))


def _check_size(size: int, limit: int, rel: str) -> None:
    if size > limit:
        raise OutboundFileError("FILE_TOO_LARGE", (rel,), f"over {limit:,} bytes ({limit / 1048576:g} MiB)")


def _content_type(rel: str, head: bytes) -> str:
    if _is_executable(head):
        raise OutboundFileError("FILE_TYPE_NOT_ALLOWED", (rel,))
    claimed: Optional[str] = mimetypes.guess_type(rel)[0]
    sniffed = next((mimetype for mimetype, matches in _SIGNATURES if matches(head)), None)
    if claimed in _SIGNED_TYPES and claimed != sniffed:
        raise OutboundFileError("FILE_TYPE_NOT_ALLOWED", (rel,))
    return claimed or sniffed or "application/octet-stream"


def _is_executable(head: bytes) -> bool:
    """ELF, Mach-O (and fat/Java class), or a PE whose ``MZ`` header is followed by binary data."""
    return head[:4] == b"\x7fELF" or head[:4] in _MACHO_MAGIC or (head[:2] == b"MZ" and b"\0" in head)


def _has_secret(data: bytes) -> bool:
    if b"\0" in data:
        return False
    text = data.decode("utf-8", errors="replace")
    return redact_credential_shapes(text, code_file=True, keep_phone_numbers=True) != text