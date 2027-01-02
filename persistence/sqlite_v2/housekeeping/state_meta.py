"""``StateMetaRepository`` on sqlite-v2: a plain key/value door on ``state.db``'s ``state_meta(key, value, updated_at)``.

Every verb is one statement on the table's ``UNIQUE(key)`` index. ``list_prefix`` matches ASCII letters in either case
(an ASCII case-folding ``LIKE``, which cannot seek a BINARY index by itself), so it seeks one key range per case
spelling of the prefix's first ASCII letters and keeps the ``LIKE`` matches inside them, in rowid order, which is the
order keys were first stored because an upsert keeps a stored key's row. No key prefix is routed to another table.
Every read touches state.db alone and says so (``_blame``), so a damaged page it meets marks the store corrupt.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from persistence.housekeeping.state_meta import StateMetaEntry

from .. import sql_registry
from .._backend import SQLiteV2Store, register_repository, translated
from .._holder import _blame

__all__ = ["SQLiteV2StateMetaRepository"]

_GET = sql_registry.declare("state_meta.get", "maintenance", "SELECT value FROM state_meta WHERE key = ?")
_GET_MANY = sql_registry.declare(
    "state_meta.get_many", "maintenance",
    "SELECT s.key, s.value FROM json_each(?1) k CROSS JOIN state_meta s ON s.key = k.value",
    reason="fixed key list in ?1, each an exact seek of the key index",
    expect="VIRTUAL TABLE INDEX",
)
_SET = sql_registry.declare(
    "state_meta.set", "maintenance",
    "INSERT INTO state_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
)
_BOUNDARY = sql_registry.declare(
    "state_meta.admission_boundary", "maintenance", "SELECT admission_seq FROM store WHERE singleton = 1",
)
_REPLACE = sql_registry.declare(
    "state_meta.replace", "maintenance", "UPDATE state_meta SET value = ? WHERE key = ? AND value = ?",
)
# ?1 a JSON array of disjoint [low, high) key ranges covering every case spelling of the prefix's head (each a seek of
# the BINARY key index), ?2 the prefix's LIKE pattern, which keeps exactly the ASCII case-folded matches.
_LIST_PREFIX = sql_registry.declare(
    "state_meta.list_prefix", "maintenance",
    """SELECT s.key, s.value FROM json_each(?1) r CROSS JOIN state_meta s
    ON s.key >= r.value ->> 0 AND s.key < COALESCE(r.value ->> 1, x'ff')
    WHERE s.key LIKE +?2 ESCAPE '\\' ORDER BY s.rowid""",
    reason="at most 16 key ranges (the case spellings of the prefix's first ASCII letters), each a seek of the key "
           "index; the sort orders the matched rows only",
    expect="USING INDEX sqlite_autoindex_state_meta_1 (key>? AND key<?)",
)

#: The case spellings a prefix's ranges enumerate: its head stops before the letter past this many ASCII letters.
_RANGE_LETTERS = 4


def _like_prefix(prefix: str) -> str:
    """``prefix`` as a ``LIKE ... ESCAPE '\\'`` pattern matching keys that start with it, its wildcards literal."""
    return prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def _successor(text: str) -> Optional[str]:
    """The least string above every string that starts with ``text`` (code point order, which is BINARY order on
    UTF-8), or None when none is (``text`` all U+10FFFF)."""
    while text:
        last = ord(text[-1]) + 1
        if last == 0xD800:
            last = 0xE000                                  # surrogates are not storable text
        if last <= 0x10FFFF:
            return text[:-1] + chr(last)
        text = text[:-1]
    return None


def _prefix_ranges(prefix: str) -> list[list[Optional[str]]]:
    """Disjoint ``[low, high)`` key ranges holding every key that ASCII-case-folds to start with ``prefix``: one per
    case spelling of the prefix's head (up to :data:`_RANGE_LETTERS` ASCII letters, so at most 16 ranges). A None
    high bound is the open end (the statement compares it as a BLOB, above every TEXT key)."""
    head: list[str] = []
    letters = 0
    # SQLite reads a LIKE pattern only up to its first NUL (the appended ``%`` included): the ranges cover the keys
    # starting with the text before it, and the LIKE keeps exactly what it matched before.
    for ch in prefix.split("\x00", 1)[0]:
        if ch.isascii() and ch.isalpha():
            if letters == _RANGE_LETTERS:
                break
            letters += 1
        head.append(ch)
    spellings = [""]
    for ch in head:
        cases = (ch.lower(), ch.upper()) if ch.isascii() and ch.isalpha() else (ch,)
        spellings = [s + c for s in spellings for c in cases]
    return [[low, _successor(low)] for low in sorted(spellings)]


def _require_key(key: str) -> None:
    if not key:
        raise ValueError("state_meta key must be non-empty")


class SQLiteV2StateMetaRepository:
    """Core-owned bookkeeping keys of the bound profile's ``state.db``."""

    def __init__(self, store: SQLiteV2Store) -> None:
        self._store = store

    def get(self, key: str) -> Optional[str]:
        _require_key(key)
        with translated():
            with self._store.holder().read() as conn, _blame("state"):
                row = conn.execute(_GET, (key,)).fetchone()
        return None if row is None else row[0]

    def get_many(self, keys: tuple[str, ...]) -> tuple[Optional[str], ...]:
        if not keys:
            raise ValueError("state_meta get_many requires at least one key")
        if any(not key for key in keys):
            raise ValueError("state_meta key must be non-empty")
        with translated():
            with self._store.holder().read() as conn, _blame("state"):
                rows = conn.execute(_GET_MANY, (json.dumps(list(dict.fromkeys(keys))),)).fetchall()
        found = dict(rows)
        return tuple(found.get(key) for key in keys)

    def set(self, key: str, value: str, *, patience_s: Optional[float] = None) -> None:
        _require_key(key)
        kwargs: dict[str, Any] = {} if patience_s is None else {"patience_s": max(0.0, float(patience_s))}
        with translated():
            with self._store.holder().write_txn(**kwargs) as conn:
                conn.execute(_SET, (key, value))

    def replace(self, key: str, expected: str, value: str) -> bool:
        _require_key(key)
        with translated():
            with self._store.holder().write_txn() as conn:
                return conn.execute(_REPLACE, (value, key, expected)).rowcount == 1

    def set_at_admission_boundary(self, key: str, encode: Callable[[int], str], *, expected: str | None = None) -> bool:
        """``encode`` of the store-wide admission sequence (``store.admission_seq``, which every admission raises in
        its own write) stored in one write, so later admissions are strictly greater (main ad8c14abf87, 1e22223fe83)."""
        _require_key(key)

        def write(conn: Any) -> bool:
            value = encode(int(conn.execute(_BOUNDARY).fetchone()[0]))
            if expected is None:
                conn.execute(_SET, (key, value))
                return True
            return conn.execute(_REPLACE, (value, key, expected)).rowcount == 1
        with translated():
            return bool(self._store.holder().write(write))

    def list_prefix(self, prefix: str) -> tuple[StateMetaEntry, ...]:
        if not prefix:
            raise ValueError("state_meta prefix must be non-empty")
        with translated():
            with self._store.holder().read() as conn, _blame("state"):
                rows = conn.execute(_LIST_PREFIX, (json.dumps(_prefix_ranges(prefix)),
                                                   _like_prefix(prefix))).fetchall()
        return tuple(StateMetaEntry(key, value) for key, value in rows)


register_repository("state_meta", SQLiteV2StateMetaRepository)
