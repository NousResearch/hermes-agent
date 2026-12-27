"""A read whose rows wait for other threads is answered in chunks: fewer waits, and exactly what ``fetchall`` answers."""

import random
import sqlite3
from contextlib import closing

import pytest

from persistence.sqlite._state import packed_rows
from persistence.sqlite._state.packed_rows import fetch_rows

VALUES = [None, 0, -2**63, 2**63 - 1, 2**53 + 1, 0.0, -0.0, 1.0, 5e-324, 1.7976931348623157e308, float("inf"), float("-inf"),
          float("nan"), "", "1.5", '{"blob": "00"}', "[1]", "a\x00\n\"\\\U0001f600\u2028", b"", b"\x00\xff", b"\x00", "x" * 300_000]


@pytest.fixture
def busy(monkeypatch):
    """Every read finds its rows waiting."""
    monkeypatch.setattr(packed_rows, "_WAIT_S", -1.0)


def _store(rows):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE t(n INTEGER PRIMARY KEY, v, r REAL)")
    conn.executemany("INSERT INTO t(v, r) VALUES(?, ?)", rows)
    return closing(conn)


def _shape(rows):
    return [(row.keys(), [(type(value), value) for value in row]) for row in rows]  # -0.0 equals 0.0, which a chunk returns


@pytest.mark.parametrize("sql", (
    "SELECT * FROM t ORDER BY n",
    "SELECT v AS a, r, v AS a FROM t ORDER BY n DESC LIMIT ? OFFSET 3",  # a name may repeat
    "WITH page AS (SELECT n, v FROM t) SELECT * FROM page ORDER BY n",
    "SELECT json_array(n, r) AS j, json_extract('{\"a\": [1]}', '$.a') FROM t WHERE r < 9e99 ORDER BY r, n",
    "SELECT * FROM t WHERE n < 0",
))
def test_chunks_answer_exactly_what_fetchall_answers(busy, sql):
    rng = random.Random(3)
    rows = [(value, rng.uniform(1.6e9, 1.9e9)) for value in VALUES] + [
        (rng.choice(VALUES[:-1]), rng.uniform(-1, 1) * 10 ** rng.randint(-12, 12)) for _ in range(900)]
    params = (950,) if "?" in sql else ()
    with _store(rows) as conn:
        statements = []
        expected = _shape(conn.execute(sql, params).fetchall())
        conn.set_trace_callback(statements.append)
        assert _shape(fetch_rows(conn, sql, params)) == expected
        assert len(statements) == (2 if expected else 1)  # chunks answered; the plain read was not needed again


@pytest.mark.parametrize("bad", ("CAST(x'ff' AS TEXT)", "CAST(x'eda080' AS TEXT)"))
def test_a_row_python_cannot_decode_raises_what_fetchall_raises(busy, bad):
    with _store([("fine", 1.0)] * 5) as conn:
        conn.execute(f"INSERT INTO t(v) VALUES({bad})")
        with pytest.raises(sqlite3.OperationalError) as expected:
            conn.execute("SELECT * FROM t").fetchall()
        with pytest.raises(sqlite3.OperationalError) as got:
            fetch_rows(conn, "SELECT * FROM t")
        assert str(got.value) == str(expected.value)


def test_an_sqlite_without_the_functions_still_answers(busy, monkeypatch):
    monkeypatch.setattr(packed_rows, "_wrapper", lambda *_a: ("SELECT no_such_function(*) FROM (", ")"))
    with _store([("a", 1.0), ("b", 2.0)]) as conn:
        assert [row["v"] for row in fetch_rows(conn, "SELECT * FROM t ORDER BY n")] == ["a", "b"]


def test_a_chunk_ends_at_its_size_and_a_read_that_does_not_wait_stays_plain(busy, monkeypatch):
    with _store([("x" * 50_000, 1.0)] * 40 + [("y", 1.0)] * 400) as conn:
        chunks, loads = [], packed_rows.json.loads
        monkeypatch.setattr(packed_rows.json, "loads", lambda text, **kw: chunks.append(len(text)) or loads(text, **kw))
        assert len(fetch_rows(conn, "SELECT * FROM t ORDER BY n")) == 440
        assert max(chunks) < packed_rows._CHUNK_BYTES + 60_000 and len(chunks) < 60
        chunks.clear()
        monkeypatch.setattr(packed_rows, "_WAIT_S", 60.0)
        assert len(fetch_rows(conn, "SELECT * FROM t ORDER BY n")) == 440
        assert chunks == []
