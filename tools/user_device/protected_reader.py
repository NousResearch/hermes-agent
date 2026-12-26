"""The user's-computer half of a protected file: ``hermes protected-input`` reads the file there and prints only
the typed summary :mod:`tools.user_device.protected` accepts, never a cell, a row or an exception's text.

Workbooks (``.xlsx``) are read with the standard library: hidden and very-hidden sheets, hidden rows and hidden
columns are skipped before anything is counted, so nothing in them can reach the summary. A ``.csv`` has no hidden
cells. The first visible row of a sheet names its columns; every later visible row is data, and a column's
statistics cover its numeric cells only.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterable, Iterator, Mapping

from tools.user_device.transfer import encode_transfer_answer

MAX_FILE_BYTES = 200 * 1024 * 1024
MAX_SHEETS = 50
MAX_COLUMNS = 200
NAME_MAX = 64

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
       "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
       "pr": "http://schemas.openxmlformats.org/package/2006/relationships"}
_CELL = re.compile(r"^([A-Z]{1,3})(\d+)$")


class ProtectedReadError(Exception):
    """A refusal named by *code* alone: the answer never carries a message read from the file."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _parse(data: bytes):
    # health: allow PLC0415 -- call-time like tools/builtin/files/extract.py: an env without it refuses the read
    from defusedxml.ElementTree import fromstring
    return fromstring(data)


def _column_index(letters: str) -> int:
    index = 0
    for ch in letters:
        index = index * 26 + (ord(ch) - 64)
    return index


def _column_letters(index: int) -> str:
    out = ""
    while index:
        index, rem = divmod(index - 1, 26)
        out = chr(65 + rem) + out
    return out


def _text(node) -> str:
    return "".join(t.text or "" for t in node.iter(f"{{{_NS['m']}}}t"))


def _shared_strings(book: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in book.namelist():
        return []
    root = _parse(book.read("xl/sharedStrings.xml"))
    return [_text(si) for si in root.findall("m:si", _NS)]


def _visible_sheets(book: zipfile.ZipFile) -> list[tuple[str, str]]:
    """``(name, part path)`` of each sheet whose state is visible, in workbook order."""
    rels = _parse(book.read("xl/_rels/workbook.xml.rels"))
    targets = {rel.get("Id"): rel.get("Target") or "" for rel in rels.findall("pr:Relationship", _NS)}
    workbook = _parse(book.read("xl/workbook.xml"))
    sheets = []
    for sheet in workbook.findall("m:sheets/m:sheet", _NS):
        if (sheet.get("state") or "visible") != "visible":
            continue
        target = targets.get(sheet.get(f"{{{_NS['r']}}}id"), "")
        part = target.lstrip("/") if target.startswith("/") else str(PurePosixPath("xl") / target)
        sheets.append((sheet.get("name") or "", part))
    return sheets[:MAX_SHEETS]


def _hidden_columns(root) -> set[int]:
    hidden: set[int] = set()
    for col in root.findall("m:cols/m:col", _NS):
        if col.get("hidden") in ("1", "true"):
            hidden.update(range(int(col.get("min") or 0), int(col.get("max") or 0) + 1))
    return hidden


def _cell_value(cell, strings: list[str]):
    kind = cell.get("t")
    if kind == "inlineStr":
        node = cell.find("m:is", _NS)
        return _text(node) if node is not None else ""
    raw = cell.findtext("m:v", default=None, namespaces=_NS)
    if raw is None:
        return None
    if kind == "s":
        return strings[int(raw)]
    if kind in ("str", "e", "b"):
        return raw if kind == "str" else None
    return float(raw)


def _sheet_rows(book: zipfile.ZipFile, part: str, strings: list[str]) -> Iterator[dict[int, object]]:
    """Each visible row as ``{column index: value}`` over the visible columns."""
    root = _parse(book.read(part))
    hidden_columns = _hidden_columns(root)
    for row in root.findall("m:sheetData/m:row", _NS):
        if row.get("hidden") in ("1", "true"):
            continue
        values: dict[int, object] = {}
        for cell in row.findall("m:c", _NS):
            match = _CELL.match(cell.get("r") or "")
            if not match:
                continue
            column = _column_index(match.group(1))
            if column in hidden_columns or column > MAX_COLUMNS:
                continue
            value = _cell_value(cell, strings)
            if value is not None:
                values[column] = value
        yield values


def _number(value) -> float | None:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    try:
        number = float(str(value).replace(",", "").strip())
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _summarize(name: str, rows: Iterable[Mapping[int, object]]) -> dict:
    headers: dict[int, str] = {}
    stats: dict[int, list[float]] = {}
    data_rows = 0
    width = 0
    for values in rows:
        if not values:
            continue
        width = max(width, max(values))
        if not headers:
            headers = {col: str(value)[:NAME_MAX] for col, value in values.items()}
            continue
        data_rows += 1
        for col, value in values.items():
            number = _number(value)
            if number is not None:
                stats.setdefault(col, []).append(number)
    columns = []
    for col in sorted(stats):
        nums = stats[col]
        columns.append({"column": _column_letters(col), "header": headers.get(col, ""), "count": len(nums),
                        "sum": math.fsum(nums), "mean": math.fsum(nums) / len(nums), "min": min(nums), "max": max(nums)})
    return {"name": name[:NAME_MAX], "rows": data_rows, "columns": width,
            "headers": [headers[col] for col in sorted(headers)], "numeric": columns}


def _xlsx(path: Path) -> list[dict]:
    with zipfile.ZipFile(path) as book:
        strings = _shared_strings(book)
        return [_summarize(name, _sheet_rows(book, part, strings)) for name, part in _visible_sheets(book)]


def _csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as handle:
        reader = csv.reader(io.StringIO(handle.read()))
        rows = ({i + 1: v for i, v in enumerate(row[:MAX_COLUMNS]) if v.strip()} for row in reader)
        return [_summarize(path.name, rows)]


_READERS = {".xlsx": ("xlsx", _xlsx), ".xlsm": ("xlsx", _xlsx), ".csv": ("csv", _csv)}


def read_protected(payload: dict) -> dict:
    """The summary of the file *payload* names: ``open`` (kind, size, a content digest) or ``summary``."""
    path = Path(str(payload.get("path") or ""))
    if not path.is_absolute():
        raise ProtectedReadError("PROTECTED_BAD_REQUEST")
    reader = _READERS.get(path.suffix.lower())
    if reader is None:
        raise ProtectedReadError("PROTECTED_UNSUPPORTED_TYPE")
    if not path.is_file():
        raise ProtectedReadError("PROTECTED_NOT_FOUND")
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise ProtectedReadError("PROTECTED_TOO_LARGE")
    kind, read = reader
    if payload.get("operation") == "open":
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        return {"kind": kind, "bytes": size, "digest": digest}
    if payload.get("operation") != "summary":
        raise ProtectedReadError("PROTECTED_BAD_REQUEST")
    return {"kind": kind, "sheets": read(path)}


def main(_args=None) -> None:
    """``hermes protected-input``: one JSON request on stdin, one answer envelope on stdout. Every failure,
    including a parser's, is answered with a code alone: its text could quote the file."""
    try:
        payload = json.loads(sys.stdin.buffer.read(64 * 1024))
        result = read_protected(payload if isinstance(payload, dict) else {})
    except ProtectedReadError as exc:
        result = {"error": {"code": exc.code}}
    except Exception:  # health: allow BLE001 -- the boundary: any parser failure answers with a code, never its text
        result = {"error": {"code": "PROTECTED_UNREADABLE"}}
    print(encode_transfer_answer(result), flush=True)