"""The Windows payload's ``uv-cache.hpkg``: a uv cache that borrows what the payload venv already ships.

The venv was installed from the cache's own archives, and an MSIX cannot hold links, so the pack
leaves those files out and lists them in ``VENV_FILES_NAME`` with the venv path and SHA-256 of each.
``PayloadCacheArchive`` lists and reads both kinds alike, so an offline rebuild gets the same bytes.

Release signing runs after the pack and rewrites the venv's executables. Authenticode only touches
the header checksum, the certificate-table entry and the bytes from that table on, so the original
values of those are stored too and put back on read. Any mismatch is an ``OSError``.
"""
from __future__ import annotations

import base64
from collections.abc import Iterable
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import struct
from typing import IO
import zipfile

from pm.filesystem import long_root

VENV_FILES_NAME = ".venv-files.json"
_PE_CHECKSUM = 64  # offset in the optional header, PE32 and PE32+ alike


def _typed_row(row: object, *types: tuple[type, ...]) -> list:
    """*row* as a JSON list with one value of each of *types* (a boolean is not an int), or a ``ValueError``."""
    if (not isinstance(row, list) or len(row) != len(types)
            or not all(type(value) in allowed for value, allowed in zip(row, types))):
        raise ValueError(f"malformed record {str(row)[:200]}")
    return row


@dataclass(frozen=True)
class _Signable:
    """What signing changes in one executable: its original checksum, table entry and tail."""

    checksum_at: int
    checksum: bytes
    table_at: int
    table: bytes
    cut: int
    tail: bytes

    @classmethod
    def of(cls, data: bytes) -> _Signable | None:
        if data[:2] != b"MZ" or len(data) < 64:
            return None
        pe = struct.unpack_from("<I", data, 60)[0]
        optional = pe + 24
        if data[pe:pe + 4] != b"PE\0\0" or len(data) < optional + 2:
            return None
        directories = {0x10B: 96, 0x20B: 112}.get(struct.unpack_from("<H", data, optional)[0])
        if directories is None or len(data) < optional + directories + 40:
            return None
        checksum_at, table_at = optional + _PE_CHECKSUM, optional + directories + 32
        cut = min(struct.unpack_from("<I", data, table_at)[0] or len(data), len(data))
        if cut < table_at + 8:
            return None
        return cls(checksum_at, data[checksum_at:checksum_at + 4], table_at, data[table_at:table_at + 8],
                   cut, data[cut:])

    def restore(self, data: bytes) -> bytes:
        original = bytearray(data[:self.cut])
        original[self.checksum_at:self.checksum_at + 4] = self.checksum
        original[self.table_at:self.table_at + 8] = self.table
        return bytes(original) + self.tail

    def to_json(self) -> list[int | str]:
        return [self.checksum_at, self.checksum.hex(), self.table_at, self.table.hex(), self.cut,
                base64.b64encode(self.tail).decode("ascii")]

    @classmethod
    def from_json(cls, row: object) -> _Signable:
        checksum_at, checksum, table_at, table, cut, tail = _typed_row(
            row, (int,), (str,), (int,), (str,), (int,), (str,))
        return cls(checksum_at, bytes.fromhex(checksum), table_at, bytes.fromhex(table), cut,
                   base64.b64decode(tail, validate=True))


@dataclass(frozen=True)
class VenvFile:
    """A cache file read from the payload venv: ``member`` of the ``.hpkg`` at ``source``, or ``source`` itself."""

    filename: str
    file_size: int
    sha256: str
    source: str
    member: str | None
    signable: _Signable | None

    @classmethod
    def from_json(cls, filename: str, row: object) -> VenvFile:
        size, digest, source, member, signable = _typed_row(
            row, (int,), (str,), (str,), (str, type(None)), (list, type(None)))
        if size < 0:
            raise ValueError(f"negative size for {filename}")
        _member_parts(source)
        return cls(filename, size, digest, source, member,
                   None if signable is None else _Signable.from_json(signable))


CacheMember = tuple[tuple[str, ...], zipfile.ZipInfo | VenvFile]
"""A cache file's path parts and where ``PayloadCacheArchive`` reads it from."""


def _venv_index(payload: Path, venv: Path, sizes: set[int]) -> dict[str, tuple[str, str | None]]:
    """SHA-256 to location for every venv file, loose or in an ``.hpkg``, of one of *sizes*."""
    index: dict[str, tuple[str, str | None]] = {}
    for directory, dirs, names in os.walk(long_root(venv)):
        dirs.sort()
        for name in sorted(names):
            path = Path(directory, name)
            source = path.relative_to(long_root(payload)).as_posix()
            if path.stat().st_size in sizes:
                index.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), (source, None))
            if path.suffix == ".hpkg":
                with zipfile.ZipFile(path) as package:
                    for info in package.infolist():
                        if info.file_size in sizes:
                            digest = hashlib.sha256(package.read(info)).hexdigest()
                            index.setdefault(digest, (source, info.filename))
    return index


def borrow_from_venv(entries: Iterable[tuple[str, Path]], payload: Path,
                     venv: Path) -> tuple[list[tuple[str, Path]], bytes]:
    """Split cache *entries* into those to pack and the manifest of those *venv* holds byte for byte."""
    entries = list(entries)
    sizes = {path.stat().st_size for name, path in entries if name.startswith("archive-v0/")} - {0}
    index = _venv_index(payload, venv, sizes)
    packed: list[tuple[str, Path]] = []
    rows: dict[str, list] = {}
    for name, path in entries:
        # Only unpacked wheels: the seed plan reads every other entry to find the buckets it needs.
        data = path.read_bytes() if name.startswith("archive-v0/") else b""
        digest = hashlib.sha256(data).hexdigest()
        if not data or digest not in index:
            packed.append((name, path))
            continue
        signable = _Signable.of(data)
        rows[name] = [len(data), digest, *index[digest], signable and signable.to_json()]
    return packed, json.dumps({"schema": 1, "files": rows}, separators=(",", ":"), sort_keys=True).encode()


def _member_parts(filename: str) -> tuple[str, ...]:
    """Validate and split one member path; reject escapes and drive prefixes."""
    normalized = filename.replace("\\", "/")
    parts = tuple(part for part in normalized.split("/") if part)
    if normalized.startswith("/") or not parts or any(
            part in (".", "..") or ":" in part or "\0" in part for part in parts):
        raise OSError(f"unsafe uv-cache archive member: {filename!r}")
    return parts


class PayloadCacheArchive:
    """``uv-cache.hpkg`` opened for reading, with the files it borrows from the venv beside it."""

    def __init__(self, path: Path):
        # An installed MSIX already puts venv files near MAX_PATH.
        self._payload = long_root(path.parent)
        self._zip = zipfile.ZipFile(self._payload / path.name, "r")
        self._packages: dict[str, zipfile.ZipFile] = {}

    def __enter__(self) -> PayloadCacheArchive:
        return self

    def __exit__(self, *_exc: object) -> None:
        for package in (*self._packages.values(), self._zip):
            package.close()

    def _borrowed(self) -> list[VenvFile]:
        if VENV_FILES_NAME not in self._zip.namelist():
            return []
        try:
            manifest = json.loads(self._zip.read(VENV_FILES_NAME))
            if manifest["schema"] != 1:
                raise ValueError(f"schema {manifest['schema']}")
            return [VenvFile.from_json(name, row) for name, row in manifest["files"].items()]
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise OSError(f"unreadable uv-cache venv file list: {exc}") from exc

    def members(self, skip: Iterable[str] = ()) -> list[CacheMember]:
        """Every cache file as ``(path parts, info)``, ``archive-v0/`` first; root files in *skip* left out."""
        hidden = {VENV_FILES_NAME, *skip}
        members: list[CacheMember] = []
        for info in (*self._zip.infolist(), *self._borrowed()):
            if isinstance(info, zipfile.ZipInfo) and info.is_dir():
                continue
            parts = _member_parts(info.filename)
            if len(parts) > 1 or parts[0] not in hidden:
                members.append((parts, info))
        members.sort(key=lambda item: (item[0][0] != "archive-v0", item[0]))
        return members

    def read(self, info: zipfile.ZipInfo | VenvFile) -> bytes:
        if isinstance(info, zipfile.ZipInfo):
            return self._zip.read(info)
        source = self._payload.joinpath(*_member_parts(info.source))
        if info.member is None:
            data = source.read_bytes()
        else:
            if info.source not in self._packages:
                self._packages[info.source] = zipfile.ZipFile(source, "r")
            try:
                data = self._packages[info.source].read(info.member)
            except KeyError as exc:
                raise OSError(f"{info.source} no longer holds {info.member}") from exc
        if info.signable is not None:
            data = info.signable.restore(data)
        if hashlib.sha256(data).hexdigest() != info.sha256:
            raise OSError(f"{info.source} no longer matches uv cache file {info.filename}")
        return data

    def open(self, info: zipfile.ZipInfo | VenvFile) -> IO[bytes]:
        return self._zip.open(info) if isinstance(info, zipfile.ZipInfo) else io.BytesIO(self.read(info))


def verify_archive(path: Path) -> int:
    """Read every file the seed would, packed or borrowed, and return their count.

    Raises ``OSError`` for a borrowed file that differs, ``zipfile.BadZipFile`` for a damaged packed one.
    """
    with PayloadCacheArchive(path) as archive:
        members = archive.members()
        for _parts, info in members:
            archive.read(info)
    return len(members)
