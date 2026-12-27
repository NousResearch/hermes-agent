"""Many-row reads in one SQLite step: ``sqlite3`` releases the GIL per row, so in a busy process each row waits for it."""

from __future__ import annotations

import json
import sqlite3
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from persistence.sqlite._holder import StoreHolder

# SQLite's JSON rounds doubles; epoch seconds times 2**22 are exact integers.
_REAL_SCALE = 1 << 22
# (upper bound, power of two) for smaller doubles, packed as text "<integer> <power>".
_SMALL_REALS = ((2.0 ** -9, 71), (2.0, 61), (1024.0, 52))
# The REAL columns of sessions and messages rows, and the activity times the listings compute.
_REALS = frozenset({
    "timestamp", "started_at", "ended_at", "turn_started_at", "last_activity_at", "last_read_at", "last_active",
    "_effective_last_active",
    "estimated_cost_usd", "actual_cost_usd", "compression_failure_cooldown_until", "compression_recovery_deadline",
})
# Not valid JSONB: packing it fails, and the read falls back to row by row.
_UNPACKABLE = "x'ff'"


def _packed(name: str, real: bool, blob: bool) -> str:
    column = '"' + name.replace('"', '""') + '"'
    if blob:
        return f"CASE typeof({column}) WHEN 'null' THEN NULL WHEN 'blob' THEN hex({column}) ELSE {_UNPACKABLE} END"
    if not real:
        # A REAL outside the declared columns would lose digits, and a BLOB could be taken for JSONB.
        return f"CASE WHEN typeof({column}) IN ('real', 'blob') THEN {_UNPACKABLE} ELSE {column} END"
    scaled = f"CAST({column} * {_REAL_SCALE} AS INTEGER)"
    small = "".join(
        f"WHEN abs({column}) < {bound!r} AND CAST({column} * {1 << power}.0 AS INTEGER) / {1 << power}.0 = {column} "
        f"THEN CAST({column} * {1 << power}.0 AS INTEGER) || ' {power}' "
        for bound, power in _SMALL_REALS)
    return (f"CASE WHEN {column} IS NULL THEN NULL WHEN typeof({column}) <> 'real' THEN {_UNPACKABLE} "
            f"WHEN abs({column}) < 2147483648.0 AND {scaled} / {_REAL_SCALE}.0 = {column} THEN {scaled} "
            f"{small}ELSE {_UNPACKABLE} END")


def _real(packed: int | str) -> float:
    if isinstance(packed, int):
        return packed / _REAL_SCALE
    scaled, power = packed.split()
    return int(scaled) / (1 << int(power))


def fetch_all(conn: sqlite3.Connection, sql: str, params: Sequence[Any] = (), *,
              reals: frozenset[str] = _REALS,
              blobs: frozenset[str] = frozenset({"display_identity"})) -> list[sqlite3.Row]:
    """``conn.execute(sql, params).fetchall()`` as ``sqlite3.Row``s, in one step. *reals* and *blobs*: the REAL
    and BLOB columns; any other such value makes the read fall back."""
    shape = conn.execute(f"SELECT * FROM ({sql}) LIMIT 0", params)
    names = [column[0] for column in shape.description]
    packed = ", ".join(_packed(name, name in reals, name in blobs) for name in names)
    try:
        text = conn.execute(f"SELECT json_group_array(json_array({packed})) FROM ({sql})", params).fetchone()[0]
    except sqlite3.OperationalError as exc:
        if "JSON cannot hold BLOB" not in str(exc):
            raise
        return conn.execute(sql, params).fetchall()
    except sqlite3.DataError:  # longer than one SQLite value may be
        return conn.execute(sql, params).fetchall()
    rows = json.loads(text)
    for index in (i for i, name in enumerate(names) if name in reals):
        for row in rows:
            if row[index] is not None:
                row[index] = _real(row[index])
    for index in (i for i, name in enumerate(names) if name in blobs):
        for row in rows:
            if row[index] is not None:
                row[index] = bytes.fromhex(row[index])
    return [sqlite3.Row(shape, tuple(row)) for row in rows]


def read_all(holder: StoreHolder, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
    """``holder._read_all`` through :func:`fetch_all`."""
    return holder._read_retrying_ioerr(lambda conn: fetch_all(conn, sql, params))
