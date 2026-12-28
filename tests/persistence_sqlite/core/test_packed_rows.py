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
    """Every row waits, and the first is enough to ask again."""
    monkeypatch.setattr(packed_rows, "_WAIT_S", -1.0)
    monkeypatch.setattr(packed_rows, "_worth_asking_again", lambda waits, *_: waits >= 1)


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
        assert len(statements) == (2 if len(expected) > 1 else 1)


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


def test_the_switch_can_come_at_any_row(monkeypatch):
    monkeypatch.setattr(packed_rows, "_WAIT_S", -1.0)
    for size in (0, 1, 2, 49, 50, 51, 101):
        with _store([(VALUES[n % 10], n / 7) for n in range(size)]) as conn:
            expected = _shape(conn.execute("SELECT * FROM t ORDER BY n DESC").fetchall())
            for chunks_fail in (False, True):
                if chunks_fail:
                    monkeypatch.setattr(packed_rows, "_wrapper", lambda *_a: ("SELECT no_such_function(*) FROM (", ")"))
                for position in range(size + 2):
                    monkeypatch.setattr(packed_rows, "_worth_asking_again", lambda waits, *_, at=position: waits >= at)
                    assert _shape(fetch_rows(conn, "SELECT * FROM t ORDER BY n DESC")) == expected, (size, position)
            monkeypatch.undo()
            monkeypatch.setattr(packed_rows, "_WAIT_S", -1.0)


@pytest.fixture
def read(monkeypatch):
    """``read(rows, scan, work, wait, disk)``: how often a read is asked whose first row takes *scan* seconds, and
    each step *work* seconds of processor and *wait* of waiting, for a disk if *disk*."""
    clock = {"wall": 0.0, "cpu": 0.0, "disk": 0}

    class Time:
        perf_counter = staticmethod(lambda: clock["wall"])
        thread_time = staticmethod(lambda: clock["cpu"])

    monkeypatch.setattr(packed_rows, "time", Time)
    monkeypatch.setattr(packed_rows, "_disk_reads", lambda: clock["disk"], raising=False)

    def read(rows, scan=0.0, work=0.0, wait=0.007, disk=False, first_wait=0.0):
        statements = []

        def step(n):
            clock["wall"] += work + wait + (scan + first_wait if n == 1 else 0)
            clock["cpu"] += work + (scan if n == 1 else 0)
            clock["disk"] += disk
            return n

        with _store([("a", 1.0)] * rows) as conn:
            conn.create_function("step", 1, step)
            conn.set_trace_callback(statements.append)
            assert [row[0] for row in fetch_rows(conn, "SELECT step(n) FROM t ORDER BY n")] == list(range(1, rows + 1))
        return len(statements)

    return read


def test_a_read_is_asked_again_only_when_that_can_pay(read):
    assert read(200) == 2
    assert read(200, scan=0.050) == 2  # its waits soon outweigh a scan
    assert read(1) == read(4) == 1  # few rows: the wait on the last one gains nothing
    assert read(50, work=0.040) == 1  # 50 hits of a slow scan: asking again repeats the scan
    assert read(20, scan=2.0) == 1
    assert read(200, disk=True) == 1  # a cold disk, and nobody else working
    assert read(200, first_wait=0.5) == 2  # what the first step waited is not the query's work


def test_an_interrupted_read_leaves_nothing_open(busy, monkeypatch):
    def interrupt(*_args, **_kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(packed_rows.json, "loads", interrupt)
    with _store([("a", 1.0)] * 5) as conn:
        try:
            fetch_rows(conn, "SELECT * FROM t")
        except KeyboardInterrupt:  # its traceback still holds the frame of the read
            conn.execute("DROP TABLE t")  # refused while a statement is open
        else:
            pytest.fail("the read was not interrupted")
