"""The partial index ``sc4_origins_unowned`` (spec 036, P2 row E1) and the owner backfill it serves.

The planner takes a partial index for a statement only when the statement's WHERE implies the index's, so the index's
WHERE is the backfill predicate verbatim. These tests fail when the two drift apart: in text (the planner's implication
check is textual in practice), and in the rows each selects on crafted ``profile_name`` values."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path

from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.conversation import sessions  # declares the backfill statements
from persistence.sqlite_v2.ddl import state as state_ddl

INDEX = "sc4_origins_unowned"
STATEMENTS = ("sessions.backfill_owners.probe", "sessions.backfill_owners")

# NULL, empty, U+0020 runs, other whitespace (one-argument trim() strips U+0020 only), and owned names.
PROFILE_NAMES = (None, "", " ", "  ", "   ", "\t", "\n", " \t", "\u00a0", " \u00a0", " x", "x ", "!", " !", "a", "default")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _index_where() -> str:
    m = re.search(rf"CREATE INDEX {INDEX} ON session_origins\(profile_name\) WHERE (.*?);", state_ddl.SQL, re.DOTALL)
    assert m, f"{INDEX} is not declared on session_origins(profile_name) in ddl/state.py"
    return _norm(m.group(1))


def _statement_where(name: str) -> str:
    sql = _norm(sql_registry.get(name).sql)
    m = re.search(r"\bWHERE (.*?)\)?$", sql)
    assert m, name
    return m.group(1)


def test_the_index_where_is_each_backfill_statements_predicate_verbatim():
    where = _index_where()
    assert where == "profile_name IS NULL OR trim(profile_name) = ''"
    for name in STATEMENTS:
        assert _statement_where(name) == where, name


def test_the_index_holds_exactly_the_rows_the_backfill_selects(tmp_path: Path):
    StoreHolder(tmp_path / "state.db").close()
    with closing(sqlite3.connect(str(tmp_path / "state.db"), isolation_level=None)) as conn:
        conn.execute("BEGIN")
        conn.execute("INSERT INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
        for i, name in enumerate(PROFILE_NAMES):
            sid = f"s{i:02d}"
            conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) "
                         "VALUES (?, 'uid:1', 'cli', 0)", (sid,))
            conn.execute("INSERT INTO session_origins(session_id, source, profile_name, updated_at) "
                         "VALUES (?, 'cli', ?, 0)", (sid, name))
        conn.execute("COMMIT")
        predicate = _statement_where("sessions.backfill_owners")
        by_index = conn.execute(f"SELECT session_id FROM session_origins INDEXED BY {INDEX} WHERE {predicate} "
                                "ORDER BY session_id").fetchall()
        by_table = conn.execute(f"SELECT session_id FROM session_origins NOT INDEXED WHERE {predicate} "
                                "ORDER BY session_id").fetchall()
        assert by_index == by_table
        assert [PROFILE_NAMES[int(sid[1:])] for sid, in by_table] == [None, "", " ", "  ", "   "]
        assert conn.execute(sql_registry.get("sessions.backfill_owners.probe").sql).fetchone() == (1,)
        conn.execute(sql_registry.get("sessions.backfill_owners").sql, ("default", 1.0))
        assert conn.execute(f"SELECT COUNT(*) FROM session_origins INDEXED BY {INDEX} WHERE {predicate}"
                            ).fetchone() == (0,)
        assert conn.execute(sql_registry.get("sessions.backfill_owners.probe").sql).fetchone() == (0,)
