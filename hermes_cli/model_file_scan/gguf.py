"""GGUF structure check: header, embedded templates, and bytes no tensor accounts for.

Separate from ``local_runtime.gguf``, which prices files it assumes are honest. Every length here is
checked against the file before it is read, so a hostile header cannot make the scan allocate or loop
without limit. Tensor data is never read.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import BinaryIO

from hermes_cli.local_runtime.gguf import tensor_nbytes
from hermes_cli.model_file_scan.findings import FileScan, Severity, printable
from hermes_cli.model_file_scan.text_rules import check_text

_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9
_MAX_STRING = 16 << 20
_MAX_KV = 1 << 16
_MAX_TENSORS = 1 << 16
_MAX_ALIGNMENT = 1 << 16
_MAX_DIMS = 4            # GGML_MAX_DIMS
_MAX_ARRAY_DEPTH = 4
_MAX_ARRAY_ITEMS = 1 << 24   # in the whole header, so a hostile file cannot stall startup
_MAX_GAP_READ = 1 << 20
_TEMPLATE_KEY = "tokenizer.chat_template"
_CLAIM_KEYS = {
    "general.name": "name",
    "general.organization": "organization",
    "general.quantized_by": "quantized by",
    "general.repo_url": "repository",
    "general.source.url": "source",
    "general.base_model.0.repo_url": "base model",
}
_PAST_END = "a length in the header points past the end of the file"
_U64 = struct.Struct("<Q")
_STRING_BUFFER = 4 << 20


class MalformedGGUF(ValueError):
    pass


class _Reader:
    def __init__(self, f: BinaryIO, size: int):
        self.f, self.size = f, size
        self.items_left = _MAX_ARRAY_ITEMS

    def take(self, n: int) -> bytes:
        if n > self.size - self.f.tell():
            raise MalformedGGUF(_PAST_END)
        return self.f.read(n)

    def skip(self, n: int) -> None:
        if n > self.size - self.f.tell():
            raise MalformedGGUF(_PAST_END)
        self.f.seek(n, 1)

    def num(self, code: str):
        return struct.unpack(f"<{code}", self.take(struct.calcsize(f"<{code}")))[0]

    def string(self) -> str:
        n = self.num("Q")
        if n > _MAX_STRING:
            raise MalformedGGUF(f"a string in the header claims {n:,} bytes")
        return self.take(n).decode("utf-8", errors="replace")

    def skip_strings(self, count: int) -> None:
        """Token lists hold hundreds of thousands of strings; walking them in one buffer keeps the
        check cheap enough to run whenever a model is selected."""
        start, pos, buf = self.f.tell(), 0, b""
        for _ in range(count):
            if pos + 8 > len(buf):
                start, pos = start + pos, 0
                if start > self.size - 8:
                    raise MalformedGGUF(_PAST_END)
                self.f.seek(start)
                buf = self.f.read(_STRING_BUFFER)
            pos += 8 + _U64.unpack_from(buf, pos)[0]
        if start + pos > self.size:
            raise MalformedGGUF(_PAST_END)
        self.f.seek(start + pos)

    def value(self, vtype: int, depth: int = 0):
        """A metadata value; arrays are checked and skipped (returns None)."""
        if vtype == _STRING:
            return self.string()
        if vtype != _ARRAY:
            if vtype not in _SCALARS:
                raise MalformedGGUF(f"unknown metadata type {vtype}")
            return self.num(_SCALARS[vtype])
        item, count = self.num("I"), self.num("Q")
        if item in _SCALARS:
            self.skip(struct.calcsize(f"<{_SCALARS[item]}") * count)
            return None
        self.items_left -= count
        if depth >= _MAX_ARRAY_DEPTH or self.items_left < 0:
            raise MalformedGGUF("a metadata array is nested or sized beyond any real model")
        if item == _STRING:
            self.skip_strings(count)
            return None
        for _ in range(count):
            self.value(item, depth + 1)
        return None


def _read_metadata(r: _Reader, n_kv: int) -> dict[str, object]:
    metadata: dict[str, object] = {}
    for _ in range(n_kv):
        key = r.string()
        if key in metadata:
            raise MalformedGGUF(f"metadata key {printable(key, 60)!r} appears twice")
        metadata[key] = r.value(r.num("I"))
    return metadata


def _read_extents(r: _Reader, n_tensors: int, alignment: int) -> tuple[list[tuple[int, int]], set[int]]:
    """``(offset, size)`` of every tensor in file order, and the types whose size is unknown."""
    extents, unknown = [], set()
    for _ in range(n_tensors):
        r.string()
        n_dims = r.num("I")
        if n_dims > _MAX_DIMS:
            raise MalformedGGUF(f"a tensor claims {n_dims} dimensions")
        elems = math.prod([r.num("Q") for _ in range(n_dims)])
        ggml_type, offset = r.num("I"), r.num("Q")
        if offset % alignment:
            raise MalformedGGUF("a tensor starts at an unaligned offset")
        nbytes = tensor_nbytes(ggml_type, elems)
        if nbytes is None:
            unknown.add(ggml_type)
        else:
            extents.append((offset, nbytes))
    return sorted(extents), unknown


def _is_padding(f: BinaryIO, start: int, length: int, alignment: int) -> bool:
    if length >= alignment:
        return False
    f.seek(start)
    return not any(f.read(length))


def _first_nonzero(f: BinaryIO, start: int, length: int) -> bytes:
    f.seek(start)
    return f.read(min(length, _MAX_GAP_READ)).lstrip(b"\0")[:8]


def _check_extents(scan: FileScan, f: BinaryIO, size: int, data_start: int, alignment: int,
                   extents: list[tuple[int, int]]) -> None:
    """Every byte after the header must belong to a tensor or be alignment padding."""
    cursor = 0
    gaps: list[tuple[int, int]] = []
    for offset, nbytes in extents:
        if offset < cursor:
            raise MalformedGGUF("two tensors overlap")
        if data_start + offset + nbytes > size:
            missing = data_start + offset + nbytes - size
            scan.add(Severity.WARNING, "truncated",
                     f"the file ends {missing:,} bytes before its tensor data does "
                     "(an unfinished download, or a damaged file)")
            return
        if offset > cursor and not _is_padding(f, data_start + cursor, offset - cursor, alignment):
            gaps.append((data_start + cursor, offset - cursor))
        cursor = offset + nbytes
    if gaps:
        scan.add(Severity.WARNING, "gap", f"{sum(n for _, n in gaps):,} bytes between tensors belong to no tensor",
                 _first_nonzero(f, *gaps[0]).hex(" "))
    extra = size - data_start - cursor
    if extra > 0 and not _is_padding(f, data_start + cursor, extra, alignment):
        scan.add(Severity.WARNING, "trailing-data",
                 f"{extra:,} extra bytes follow the model data; a real GGUF ends with its last tensor",
                 _first_nonzero(f, data_start + cursor, extra).hex(" "))


def _scan_open(scan: FileScan, f: BinaryIO, size: int) -> None:
    r = _Reader(f, size)
    if r.take(4) != b"GGUF":
        raise MalformedGGUF("the file is named .gguf but does not start with the GGUF signature")
    version = r.num("I")
    if version not in (2, 3):
        scan.skipped.append(f"every GGUF check: format version {version} is not one this scan reads")
        return
    n_tensors, n_kv = r.num("Q"), r.num("Q")
    if n_tensors > _MAX_TENSORS or n_kv > _MAX_KV:
        raise MalformedGGUF(f"the header claims {n_tensors:,} tensors and {n_kv:,} metadata entries")
    metadata = _read_metadata(r, n_kv)

    for key, value in metadata.items():
        if key.startswith(_TEMPLATE_KEY) and isinstance(value, str):
            scan.templates[key] = value
            check_text(scan, value, f"the chat template ({printable(key, 60)})")
    for key, label in _CLAIM_KEYS.items():
        if isinstance(value := metadata.get(key), str) and value.strip():
            scan.claims[label] = printable(value)

    alignment = metadata.get("general.alignment", 32)
    if not isinstance(alignment, int) or not 0 < alignment <= _MAX_ALIGNMENT or alignment & (alignment - 1):
        raise MalformedGGUF(f"the alignment {alignment!r} is not a power of two in the usual range")
    extents, unknown = _read_extents(r, n_tensors, alignment)
    if unknown:
        types = ", ".join(map(str, sorted(unknown)))
        scan.skipped.append(f"extra bytes after the model data: tensor type {types} has no known size here")
        return
    data_start = (f.tell() + alignment - 1) // alignment * alignment
    if n_tensors == 0 and size <= data_start:
        return
    _check_extents(scan, f, size, data_start, alignment, extents)


def scan_gguf(path: Path) -> FileScan:
    scan = FileScan(path)
    with open(path, "rb") as f:
        try:
            _scan_open(scan, f, path.stat().st_size)
        except MalformedGGUF as exc:
            scan.add(Severity.DANGER, "malformed", f"malformed GGUF: {exc}")
            scan.skipped.append("the GGUF checks after the malformed part")
    return scan
