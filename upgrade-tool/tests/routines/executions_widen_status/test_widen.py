"""The tagged rebuild copies the live declaration and its rows inside a transaction."""

import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.executions_open_memory import Memory
from hermes_upgrade.routines.executions_widen_status.since_0_22_6 import pending, run


def test_widen_copies_extension_from_original_ddl() -> None:
    state = PassState(
        "0.22.6",
        Mock(spec=HomeView),
        "cron/executions.db",
        Memory(False, False, False),
        Mock(spec=StepContext),
    )
    with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
        db.execute(
            "CREATE TABLE executions(id TEXT, extension TEXT, status TEXT CHECK(status IN ('unknown')))"
        )
        db.execute("INSERT INTO executions VALUES ('old','local data','unknown')")
        assert pending(db, state)
        run(db, state)
        assert not pending(db, state)
        db.execute("INSERT INTO executions VALUES ('new',NULL,'missed'), ('third',NULL,'cancelled')")
        assert db.execute("SELECT * FROM executions ORDER BY rowid").fetchall() == [
            ("old", "local data", "unknown"),
            ("new", None, "missed"),
            ("third", None, "cancelled"),
        ]


@pytest.mark.parametrize("view", [False, True])
@pytest.mark.parametrize(
    "check",
    [
        "",
        ' CHECK(status IN ("unknown"))',
        " CHECK(status IN ('unknown' ))",
        " CHECK(status IN ('unknown','missed'))",
    ],
)
def test_unchanged_declaration_never_begins(check, view) -> None:
    state = Mock(invocation=set())
    with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
        db.execute(f"CREATE TABLE executions(status TEXT{check})")
        db.execute("CREATE INDEX local_status ON executions(status)")
        if view:
            db.execute("CREATE VIEW local_view AS SELECT status FROM executions")
        before = db.serialize()
        sql = []
        db.set_trace_callback(sql.append)
        assert pending(db, state) == bool(check)
        run(db, state)
        assert not any("BEGIN" in statement for statement in sql)
        assert db.serialize() == before


def test_first_replacement_and_locked_recheck() -> None:
    ddl = "CREATE TABLE executions(status CHECK(status IN ('unknown')), alt CHECK(alt IN ('unknown')))"
    with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
        db.execute(ddl)
        sql = []
        db.set_trace_callback(sql.append)
        run(db, Mock())
        assert sql[1] == "BEGIN IMMEDIATE"
        assert sql[0] == sql[2] and sql[0].startswith("SELECT sql")
        assert sql[-1] == "COMMIT"
        (actual,) = db.execute("SELECT sql FROM sqlite_schema WHERE name='executions'").fetchone()
        assert actual == (
            "CREATE TABLE executions(status CHECK(status IN ('unknown','cancelled','missed')), "
            "alt CHECK(alt IN ('unknown')))"
        )
