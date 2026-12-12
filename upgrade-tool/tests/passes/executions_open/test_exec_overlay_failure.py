"""Fatal opens and DDL leave the original ledger byte-identical."""

import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_open import KEY, migration

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run


def test_late_ledger_timeouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    installation = discover(tmp_path)
    evidence = detect(installation)
    step = migration("0.23.5", "0.23.6")
    connect = sqlite3.connect
    observed = {}

    def connect_with_trace(database, *args, **kwargs):
        db = connect(database, *args, **kwargs)
        if isinstance(database, Path) and database != path:

            def trace(statement):
                sql = statement.strip().lower()
                if sql.startswith("pragma busy_timeout="):
                    observed["latest"] = int(sql.split("=")[1])
                if sql.startswith("create table if not exists "):
                    observed[sql.split()[5]] = observed.get("latest")

            db.set_trace_callback(trace)
        return db

    monkeypatch.setattr(sqlite3, "connect", connect_with_trace)
    assert not run(installation, [step], reporter=Mock(spec=Reporter), evidence=evidence).owed
    assert observed == {"latest": 30000, "executions": 30000, "cron_incidents": 30000}


@pytest.mark.parametrize("phase", ["connect", "ddl", "alter", "widen-copy"])
def test_overlay_failure_does_not_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("CREATE TABLE retained(id TEXT)")
        db.execute("INSERT INTO retained VALUES ('preimage')")
        if phase == "widen-copy":
            db.execute(
                "CREATE TABLE executions(id TEXT PRIMARY KEY, status TEXT CHECK(status IN ('unknown')))"
            )
            db.execute("INSERT INTO executions VALUES ('old-attempt', 'unknown')")
    before = path.read_bytes(), path.stat().st_mode, path.stat().st_ino
    installation = discover(tmp_path)
    evidence = detect(installation)
    step = migration("0.22.5", "0.22.6") if phase == "widen-copy" else migration("0.21.5", "0.21.6")
    connect = sqlite3.connect
    faults = []
    traced = []
    staged_connections = []

    def connect_with_failure(database, *args, **kwargs):
        # Only the overlay's writable connection: probes open read-only URIs.
        is_stage = isinstance(database, Path) and database != path
        if is_stage and phase == "connect":
            faults.append(phase)
            # SQLite itself raises CANTOPEN when the filename is a directory.
            return connect(database.parent, *args, **kwargs)
        db = connect(database, *args, **kwargs)
        if is_stage:
            staged_connections.append(db)
            db.set_trace_callback(traced.append)

            def authorize(action, name, *_):
                if phase == "alter" and action == sqlite3.SQLITE_ALTER_TABLE:
                    faults.append(phase)
                    return sqlite3.SQLITE_DENY
                if phase == "widen-copy" and action == sqlite3.SQLITE_INSERT and name == "executions":
                    faults.append(phase)
                    return sqlite3.SQLITE_DENY
                if action == sqlite3.SQLITE_CREATE_INDEX and name == "idx_executions_occurrence":
                    faults.append(phase)
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            db.set_authorizer(authorize)
        return db

    monkeypatch.setattr(sqlite3, "connect", connect_with_failure)
    # Known framework difference: fatal member failures currently abort the migration.
    with pytest.raises(MigrationRolledBackError, match=r"unable to open database file|not authorized"):
        run(installation, [step], reporter=Mock(spec=Reporter), evidence=evidence)
    assert faults == [phase]
    if phase == "widen-copy":
        assert "BEGIN IMMEDIATE" in traced and "ROLLBACK" in traced
        assert traced.index("BEGIN IMMEDIATE") < traced.index("ROLLBACK")
    assert (path.read_bytes(), path.stat().st_mode, path.stat().st_ino) == before
    for db in staged_connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
            db.execute("SELECT 1")
