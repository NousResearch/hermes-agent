import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from hermes_upgrade.routines.executions_widen_status.since_0_22_6 import _rejects_status, pending, run


@pytest.mark.parametrize("rhs", ['"missed","cancelled"', "`missed`,`cancelled`", "[missed],[cancelled]"])
def test_j19_literal_minimal(rhs):
    ddl = (
        f"CREATE TABLE executions(id TEXT, status TEXT CHECK (status IN ('unknown',{rhs})), "
        "missed TEXT DEFAULT 'x', cancelled TEXT DEFAULT 'y')"
    )
    with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
        db.execute(ddl)
        db.execute("INSERT INTO executions(rowid,id,status) VALUES(23,'keep','unknown')")
        for value in ("missed", "cancelled"):
            with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
                db.execute("UPDATE executions SET status=?", (value,))
        assert _rejects_status(db, ddl) is None


# v0.22.6:cron/executions.py:108-133 leaves these declarations unchanged;
# the independent probe expectations are the results of SQLite CHECKs, not token matching.
@pytest.mark.parametrize(
    "declaration,setup,expected",
    [
        ("id TEXT, StAtUs TEXT cHeCk ( StAtUs IN ('unknown', 'running') )", "VALUES ('a','unknown')", True),
        ("id TEXT, status TEXT CHECK (status IN ('unknown', 'running'))", "VALUES ('a','unknown')", True),
        ("id TEXT CHECK (id IN ('missed','cancelled','a')),status TEXT", "VALUES ('a','unknown')", False),
        (
            "id TEXT, status TEXT, g TEXT AS (upper(status)) STORED CHECK(g IN ('UNKNOWN','RUNNING'))",
            "(id,status) VALUES ('a','unknown')",
            None,
        ),
        (
            "id TEXT, status TEXT CHECK(status IN ('unknown','running' )), "
            "local TEXT NOT NULL DEFAULT 'usable'",
            None,
            True,
        ),
        ("id TEXT, status TEXT CHECK(status IN ('unknown','running' )), local TEXT NOT NULL", None, None),
        ("id TEXT, status TEXT CHECK(status IN ('unknown','running' ))", None, True),
        (
            "id TEXT PRIMARY KEY, status TEXT CHECK(status IN ('unknown','running' ))) WITHOUT ROWID --",
            None,
            True,
        ),
        (
            "id TEXT, status TEXT, source TEXT CHECK(status IN ('unknown','running' ) OR source='special')",
            "VALUES ('a','unknown','special'),('b','unknown','ordinary')",
            None,
        ),
        (
            "id TEXT, status TEXT CHECK(status='unknown' OR rowid=9)",
            "(rowid,id,status) VALUES (9,'a','unknown')",
            None,
        ),
        (
            "id TEXT, status TEXT CHECK(status='unknown' OR gate='special'), gate TEXT DEFAULT 'ordinary'",
            "VALUES ('a','unknown','special')",
            None,
        ),
        ("id TEXT, status TEXT CHECK(status IN ('running','missed','cancelled'))", None, None),
        ("id TEXT, status TEXT CHECK(status IN ('unknown','missed'))", None, True),
        ("id TEXT, status TEXT", "trigger", False),
    ],
)
def test_constraint_witnesses(declaration, setup, expected):
    with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
        db.execute(f"CREATE TABLE executions({declaration})")
        if setup == "trigger":
            db.execute("CREATE TRIGGER stop BEFORE INSERT ON executions BEGIN SELECT RAISE(ABORT,'no'); END")
        elif setup is not None:
            db.execute(f"INSERT INTO executions {setup}")
        ddl = db.execute("SELECT sql FROM sqlite_schema WHERE name='executions'").fetchone()[0]
        assert _rejects_status(db, ddl) is expected
        if expected is None:
            db.execute("CREATE INDEX local_status ON executions(status)")
            state = Mock(invocation=set(), key="cron/executions.db")
            assert pending(db, state)
            run(db, state)
            state.ctx.owe.assert_called_once_with(
                "unknown",
                "cron/executions.db: could not verify whether the declaration admits missed and cancelled",
            )
            assert not pending(db, state)
            # The tag runs its literal rename/copy/drop only when 'missed' is absent.
            kept = db.execute("SELECT 1 FROM sqlite_schema WHERE name='local_status'").fetchone()
            assert bool(kept) == ("'missed'" in ddl)
