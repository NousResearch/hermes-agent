"""Fault-injection oracles for the tagged Kanban opener's exceptional paths."""

import sqlite3
from collections import defaultdict, deque
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from test_board_open import migrate

from hermes_upgrade.passes import board_open
from hermes_upgrade.passes.machine import Machine


class Fault:
    def __init__(self, scripts):
        self.scripts = defaultdict(deque, {sql: deque(seq) for sql, seq in scripts.items()})
        self.calls = []

    def execute(self, sql):
        self.calls.append(sql)
        seq = self.scripts[sql]
        result = seq.popleft() if seq else None
        if isinstance(result, Exception):
            raise result
        self.row = (result,) if result is not None else None
        return self

    def fetchone(self):
        return self.row


def test_wal_probe_retries_eio_and_propagates_a_different_switch_failure():
    # sqlite_support.py:70-91,452-495 at v1.0.2.
    pauses = []
    machine = replace(Machine.current(), pause=pauses.append)
    io = sqlite3.OperationalError("disk i/o error")
    db = Fault(
        {
            "PRAGMA journal_mode": [io, "delete"],
            "PRAGMA journal_mode=WAL": [io, sqlite3.OperationalError("not authorized")],
        }
    )
    with pytest.raises(sqlite3.OperationalError, match="not authorized"):
        board_open._activate_wal(db, "1.0.2", machine, True, False)
    assert pauses == [0.05, 0.05]
    assert db.calls == ["PRAGMA journal_mode"] * 2 + ["PRAGMA journal_mode=WAL"] * 2


@pytest.mark.parametrize("target,raises", [("0.21.1", True), ("0.21.2", False)])
def test_wal_fallback_restores_timeout_and_later_release_reads_back(target, raises):
    # v2026.9.11:hermes_state_wal.py:298-311 added the fallback catch.
    error = sqlite3.OperationalError
    db = Fault(
        {
            "PRAGMA journal_mode": ["delete"] * 3,
            "PRAGMA journal_mode=WAL": [error("locking protocol")],
            "PRAGMA busy_timeout": [827],
            "PRAGMA journal_mode=DELETE": [error("disk i/o error")],
        }
    )
    machine = replace(Machine.current(), pause=lambda _: pytest.fail("unexpected pause"))
    if raises:
        with pytest.raises(error, match="disk i/o error"):
            board_open._activate_wal(db, target, machine, True, False)
    else:
        assert board_open._activate_wal(db, target, machine, True, False) == "delete"
    assert db.calls[3:7] == [
        "PRAGMA busy_timeout",
        "PRAGMA busy_timeout=0",
        "PRAGMA journal_mode=DELETE",
        "PRAGMA busy_timeout=827",
    ]
    assert db.calls[7:] == ([] if raises else ["PRAGMA journal_mode"])


def test_failed_reindex_discards_only_failing_board_and_retries_on_next_open(tmp_path: Path, monkeypatch):
    # v2026.8.13:kanban_db.py:2073-2103,2174-2199 keeps backup and autocommitted
    # first REINDEX, refuses this board, and leaves the sibling eligible to open.
    path = tmp_path / "kanban.db"
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.create_collation("NOCASE", lambda a, b: (a < b) - (a > b))
        db.executescript("""
            CREATE TABLE fixture(x TEXT);
            CREATE INDEX one ON fixture(x COLLATE NOCASE);
            CREATE INDEX two ON fixture(x COLLATE NOCASE);
            INSERT INTO fixture VALUES ('1'),('2'),('3'),('4'),('5');
        """)
    sibling = tmp_path / "kanban/boards/sibling"
    sibling.mkdir(parents=True)
    (sibling / "board.json").write_text("{}")
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    original_repair = board_open.repair_indexes
    calls = []

    class FailSecond:
        def __init__(self, connection):
            self.connection = connection
            self.attempts = 0

        def __getattr__(self, attr):
            return getattr(self.connection, attr)

        def execute(self, sql):
            if sql.startswith("REINDEX"):
                calls.append(sql)
                self.attempts += 1
                if self.attempts >= 2:
                    raise sqlite3.OperationalError("disk i/o error")
            return self.connection.execute(sql)

    monkeypatch.setattr(
        board_open, "repair_indexes", lambda db, indexes: original_repair(FailSecond(db), indexes)
    )
    for run_number in (1, 2):
        skipped, owed = migrate(tmp_path, "0.20.1")
        assert not skipped
        assert len(owed) == 1 and "REINDEX" in owed[0].message
        assert calls == ['REINDEX "two"', 'REINDEX "one"', "REINDEX"] * run_number
        assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before
        (backup,) = tmp_path.glob("kanban.db.corrupt.*.bak")
        assert backup.read_bytes() == before[0]
        with closing(sqlite3.connect(sibling / "kanban.db")) as db:
            assert db.execute("SELECT count(*) FROM tasks").fetchone() == (0,)


def test_secure_delete_applies_to_event_rename(tmp_path: Path):
    # v1.0.2:hermes_cli/kanban_db_connect.py:678-681 sets this before any schema/data statements.
    path = tmp_path / "kanban.db"
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript("""
            CREATE TABLE task_events(id INTEGER PRIMARY KEY, task_id TEXT NOT NULL, kind TEXT NOT NULL,
                payload TEXT, created_at INTEGER NOT NULL);
            CREATE TABLE writes(secure INTEGER);
            CREATE TRIGGER observe AFTER UPDATE OF kind ON task_events BEGIN
              INSERT INTO writes SELECT secure_delete FROM pragma_secure_delete;
            END;
            INSERT INTO task_events VALUES(1,'task','ready','kept',1);
        """)
    assert migrate(tmp_path, "1.0.2") == (False, ())
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT secure FROM writes").fetchall() == [(1,)]
        assert db.execute("SELECT kind FROM task_events").fetchall() == [("promoted",)]
