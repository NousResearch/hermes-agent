"""The one-step transcript read answers what the row-by-row read answers, value for value and type for type."""

import sqlite3

import pytest

from persistence.sqlite._state.bulk_rows import _REALS, fetch_all
from persistence_assembly import open_persistence, profile_scope
from tests.persistence_sqlite.conftest import profile_home

SQL = "SELECT * FROM t WHERE k = ? ORDER BY id"


@pytest.mark.parametrize("values", [
    [],
    [(1, "a\0b\U0001f600\"\\\n", 1798201390.123456, None, None)],
    [(2, "second", 1798201390.7, b"\x00\xff", 1), (1, "first", 1798201390.1, None, 2)],
    [(1, b"\x00", 1.0, None, None)],  # valid JSONB for null: must stay bytes
    [(1, b"\xff", 1.0, None, None)],
    [(1, "a", float("inf"), None, None)],
    [(1, "a", 1e-9, None, None)],
    [(1, "a", -1.25, None, 0.1)],
    [(2**62, "a", None, "text identity", 2**63 - 1)],
    [(1, '{"a": 1}', 0.0, None, "[1]")],
])
def test_matches_the_row_by_row_read(values):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE t(id INTEGER, content, timestamp REAL, display_identity BLOB, extra, k)")
    conn.executemany("INSERT INTO t VALUES(?, ?, ?, ?, ?, 'x')", values)

    expected = conn.execute(SQL, ("x",)).fetchall()
    rows = fetch_all(conn, SQL, ("x",))

    assert [repr(tuple(row)) for row in rows] == [repr(tuple(row)) for row in expected]
    assert [row.keys() for row in rows] == [row.keys() for row in expected]


def test_every_real_column_of_sessions_and_messages_is_read_in_one_step():
    home = profile_home("reals")
    with open_persistence(profile_scope(home=home), eager=True):
        pass
    conn = sqlite3.connect(home / "state.db")
    try:
        declared = {row[1] for table in ("sessions", "messages")
                    for row in conn.execute(f"PRAGMA table_info({table})") if row[2].upper() == "REAL"}
    finally:
        conn.close()
    assert "started_at" in declared
    assert declared <= _REALS


class _Statements:
    def __init__(self, conn):
        self.conn, self.seen = conn, []

    def execute(self, sql, params=()):
        self.seen.append(sql)
        return self.conn.execute(sql, params)


def test_session_costs_are_exact_and_stay_in_one_step():
    import random
    rng = random.Random(7)
    costs = [0.0, 0.1, 0.0005, 1.9999999999999998, 2.0, 1023.9999999999999, 12.34, 5000.25, None]
    costs += [rng.uniform(1e-5, 10 ** rng.randint(-4, 3)) for _ in range(5000)]
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, estimated_cost_usd REAL)")
    conn.executemany("INSERT INTO t VALUES(?, ?)", enumerate(costs))
    sql = "SELECT * FROM t ORDER BY id"
    spy = _Statements(conn)

    assert [row["estimated_cost_usd"] for row in fetch_all(spy, sql)] == costs
    assert sql not in spy.seen  # no row-by-row fallback
