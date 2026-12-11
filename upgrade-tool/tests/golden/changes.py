"""Deterministic, addressable differences. Never decide ownership from rendered text."""

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from fnmatch import fnmatchcase
from itertools import zip_longest
from pathlib import PurePosixPath
from typing import Literal

from masks import COLUMNS

Kind = Literal[
    "file_missing",
    "file_extra",
    "bytes",
    "mode",
    "link",
    "object_missing",
    "object_extra",
    "sql",
    "catalog",
    "row_missing",
    "row_extra",
    "row_differs",
    "pragma",
    "invalid",
]
Patterns = Sequence[str] | set[str]


def _matches(value: str, patterns: Patterns | None) -> bool:
    if isinstance(patterns, str):
        return fnmatchcase(value, patterns)
    return any(fnmatchcase(value, p) for p in (patterns or ()))


@dataclass(frozen=True)
class Owned:
    """All of a path by default; otherwise the union of explicitly selected pieces."""

    path: str
    objects: Patterns | None = None
    tables: Patterns | None = None
    columns: dict[str, Patterns] | None = None
    rows: dict[str, Callable[[dict], bool]] | None = None
    pragmas: Patterns | None = None
    metadata: bool = False

    def includes(self, d: Difference, column: str = "") -> bool:
        if not PurePosixPath(d.path).full_match(self.path):
            return False
        if all(x is None for x in (self.objects, self.tables, self.columns, self.rows, self.pragmas)):
            return True
        if d.kind in ("object_extra", "object_missing", "sql", "catalog"):
            return _matches(d.object_name, self.objects)
        if d.kind == "pragma":
            return _matches(d.object_name, self.pragmas)
        if d.kind.startswith("row_"):
            table = d.object_name
            predicate = (self.rows or {}).get(table)
            if predicate and not predicate(d.row):
                return False
            fields = (self.columns or {}).get(table)
            if fields is not None:
                # A column-only grant never owns a row's existence.
                return d.kind == "row_differs" and _matches(column, fields)
            return _matches(table, self.tables) or predicate is not None
        return self.metadata


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _short(value: object) -> object:
    if isinstance(value, (str, dict)) and len(str(value)) > 160:
        return str(value)[:157] + "..."
    return value


@dataclass(frozen=True)
class Difference:
    kind: Kind
    home: str
    path: str
    object_name: str = ""
    object_type: str = ""
    table: str = ""
    key: dict = field(default_factory=dict)
    columns: dict[str, tuple[object, object]] = field(default_factory=dict)
    actual: object = None
    expected: object = None
    line: int | None = None
    row: dict = field(default_factory=dict, repr=False)

    def partition(self, owned: list[Owned]) -> tuple[Difference | None, Difference | None]:
        """Partition changed cells, or the indivisible existence/metadata event."""
        if self.kind != "row_differs":
            return (self, None) if any(s.includes(self) for s in owned) else (None, self)
        yes, no = {}, {}
        for column, values in self.columns.items():
            (yes if any(s.includes(self, column) for s in owned) else no)[column] = values
        return (replace(self, columns=yes) if yes else None, replace(self, columns=no) if no else None)

    def format(self) -> str:
        path = self.path if self.home == "root" else f"profiles/{self.home[8:]}/{self.path}"
        if self.kind in ("file_extra", "file_missing"):
            return f"{path}: only {'actual' if self.kind == 'file_extra' else 'expected'}"
        if self.kind.startswith("row_"):
            a, b = ({k: v[i] for k, v in self.columns.items()} for i in (0, 1))
            return (
                f"{path}::{self.table} {self.kind} {_json(self.key)}: actual {_json(a)}, expected {_json(b)}"
            )
        if self.object_type:
            path += f"::{self.table} DDL/catalog {self.object_type} {self.object_name}"
        elif self.kind == "pragma":
            path += f" PRAGMA {self.object_name}"
        elif self.line:
            path += f" line {self.line}"
        elif self.kind != "bytes":
            path += f" {self.kind}"
        return f"{path}: actual {self.actual!r}, expected {self.expected!r}"


def location(path: str) -> tuple[str, str]:
    parts = path.split("/", 2)
    if len(parts) > 1 and parts[0] == "profiles":
        return "profile:" + parts[1], parts[2] if len(parts) == 3 else "."
    return "root", path


def _indexed(table: dict, masks: list) -> dict:
    result = {}
    for i, raw in enumerate(table.get("rows", ())):
        key = {c: raw[c] for c in table["primary_key"]} or {"rowid": table["rowids"][i]}
        row = raw
        for m in masks:
            if m.where is None or m.where in raw.items():
                row = {k: v for k, v in row.items() if k != m.column}
        address = _json(key)
        if address in result:
            raise ValueError(f"non-unique declared key: {address}")
        result[address] = (key, row, raw)
    return result


def _row_changes(path: str, table: str, left: dict, right: dict, target: str) -> Iterable[Difference]:
    masks = [m for m in COLUMNS if m.target == target and path in m.stores and m.table == table]
    a, b = (_indexed(t, masks) for t in (left, right))
    for address in sorted(a.keys() | b.keys()):
        key, _, raw = a.get(address) or b[address]
        x, y = (side[address][1] if address in side else {} for side in (a, b))
        columns = {}
        for c in sorted(x.keys() | y.keys()):
            if c not in x or c not in y or _json(x[c]) != _json(y[c]):
                columns[c] = (_short(x.get(c, "<absent>")), _short(y.get(c, "<absent>")))
        if columns or address not in a or address not in b:
            kind = "row_missing" if address not in a else "row_extra" if address not in b else "row_differs"
            yield Difference(
                kind, *location(path), object_name=table, table=table, key=key, columns=columns, row=raw
            )


def _store(path: str, left: dict, right: dict, target: str) -> Iterable[Difference]:
    for name in sorted(left["pragmas"].keys() | right["pragmas"].keys()):
        x, y = left["pragmas"].get(name), right["pragmas"].get(name)
        if x != y:
            yield Difference("pragma", *location(path), object_name=name, actual=x, expected=y)
    a, b = ({(r["type"], r["name"]): r for r in side["sqlite_master"]} for side in (left, right))
    for key in sorted(a.keys() | b.keys()):
        x, y = a.get(key), b.get(key)
        if x == y:
            continue
        obj = x or y
        if not x or not y:
            kind = "object_missing" if not x else "object_extra"
        elif x["sql"] != y["sql"]:
            kind = "sql"
            x, y = x["sql"], y["sql"]
        else:
            kind = "catalog"
        yield Difference(kind, *location(path), key[1], key[0], obj["tbl_name"], actual=x, expected=y)
    for table in sorted(left["tables"].keys() | right["tables"].keys()):
        x, y = (side["tables"].get(table, {}) for side in (left, right))
        # Python considers INTEGER 1 and REAL 1.0 equal. Compare typed JSON.
        if _json(x) != _json(y):
            yield from _row_changes(path, table, x, y, target)


def changes(
    path: str, left: dict | None, right: dict | None, target: str, *, expand: bool = False
) -> Iterable[Difference]:
    loc = location(path)
    if left is None or right is None:
        yield Difference("file_missing" if left is None else "file_extra", *loc)
        if expand and "tables" in (left or right or {}):
            empty = {"pragmas": {}, "sqlite_master": [], "tables": {}}
            yield from _store(path, left or empty, right or empty, target)
        return
    if left.get("mode") != right.get("mode"):
        yield Difference("mode", *loc, actual=left.get("mode"), expected=right.get("mode"))
    if "tables" in left and "tables" in right:
        yield from _store(path, left, right, target)
    elif left.keys() != right.keys():
        yield Difference("bytes", *loc, actual=sorted(left), expected=sorted(right))
        if expand and ("tables" in left or "tables" in right):
            empty = {"pragmas": {}, "sqlite_master": [], "tables": {}}
            yield from _store(
                path, left if "tables" in left else empty, right if "tables" in right else empty, target
            )
    elif "text" in left and left["text"] != right["text"]:
        lines = zip_longest(left["text"].splitlines(keepends=True), right["text"].splitlines(keepends=True))
        for i, (x, y) in enumerate(lines, 1):
            if x != y:
                yield Difference("bytes", *loc, actual=x, expected=y, line=i)
                break
    else:
        for name in ("link", "sha256"):
            if left.get(name) != right.get(name):
                yield Difference(
                    "link" if name == "link" else "bytes", *loc, actual=left[name], expected=right[name]
                )
