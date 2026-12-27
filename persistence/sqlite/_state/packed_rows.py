"""``fetchall()`` for a process whose other threads are working.

CPython's sqlite3 gives up the interpreter around every row it steps to. Beside threads that run turns, each row then
waits its turn for it, about 7 ms: a chat of 1,000 rows took seconds in a busy gateway and 4 ms in an idle one. So a
read whose rows have to wait is asked again for its rows in chunks, one JSON value and one wait each. A read that does
not wait stays what it always was."""

import json
import sqlite3
import time
from functools import lru_cache
from typing import Any

# How long rows may wait before the read is asked for chunks instead.
_WAIT_S = 0.003
# A chunk is decoded while every other thread waits (0.1 ms at this size), so it ends at either limit. Larger ones
# open a chat no faster.
_CHUNK_ROWS = 50
_CHUNK_BYTES = 64 * 1024

# JSON would write a REAL with 15 digits; 17 read back as the same double. A BLOB would be taken for JSONB.
_CELL = ("CASE typeof({0}) WHEN 'real' THEN json(printf('%!.17g', {0}))"
         " WHEN 'blob' THEN json_object('blob', hex({0})) ELSE {0} END")


def fetch_rows(conn, sql: str, params: Any = ()) -> list[Any]:
    """``conn.execute(sql, params).fetchall()``: the same rows, or the same error."""
    cursor = conn.execute(sql, params)
    rows: list[Any] = []
    wall, cpu = time.perf_counter(), time.thread_time()
    for row in cursor:
        rows.append(row)
        elapsed = time.perf_counter() - wall
        if elapsed <= _WAIT_S:
            continue
        if elapsed - (time.thread_time() - cpu) > _WAIT_S and type(row) is sqlite3.Row and isinstance(cursor, sqlite3.Cursor):
            chunked = _fetch_chunked(conn, cursor, sql, params)
            return conn.execute(sql, params).fetchall() if chunked is None else chunked
        wall, cpu = time.perf_counter(), time.thread_time()
    return rows


@lru_cache(maxsize=32)
def _wrapper(width: int, chunk_rows: int, chunk_bytes: int) -> tuple[str, str]:
    """What goes before and after a SELECT of *width* columns to answer it in chunks, in one statement (so one
    snapshot). MATERIALIZED keeps its ORDER BY and computes each value once."""
    names = [f"c{i}" for i in range(width)]
    size = " + ".join(f"ifnull(octet_length({name}), 0)" for name in names)
    cells = ", ".join(_CELL.format(name) for name in names)
    return (f"WITH listed({', '.join(names)}) AS MATERIALIZED (", f"""),
        numbered AS (SELECT row_number() OVER () AS position, sum({size}) OVER (ROWS UNBOUNDED PRECEDING) AS bytes, * FROM listed)
        SELECT json_group_array(json_array(position, {cells})), (position - 1) / {chunk_rows} + bytes / {chunk_bytes} AS chunk
        FROM numbered GROUP BY chunk ORDER BY chunk""")


def _fetch_chunked(conn, cursor, sql: str, params: Any) -> list[Any] | None:
    """The rows of *sql* as rows of *cursor*, or None when SQLite or JSON cannot carry one of them (an SQLite without
    these functions, undecodable text): the plain read then answers, with its own error if it has one."""
    cursor.close()
    before, after = _wrapper(len(cursor.description), _CHUNK_ROWS, _CHUNK_BYTES)
    rows: list[Any] = []
    try:
        for chunk, _number in conn.execute(before + sql + after, params):
            values = json.loads(chunk, object_hook=lambda cell: bytes.fromhex(cell["blob"]))
            values.sort(key=lambda row: row[0])
            rows.extend(sqlite3.Row(cursor, tuple(row[1:])) for row in values)
    except (sqlite3.Error, ValueError, KeyError):
        return None
    return rows
