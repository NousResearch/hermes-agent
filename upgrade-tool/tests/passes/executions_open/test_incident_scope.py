import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_open import KEY, execute, migration

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run

# v2026.8.27:cron/incidents.py:89-102.
OLD = """CREATE TABLE cron_incidents (id TEXT PRIMARY KEY, job_id TEXT NOT NULL,
error_sig TEXT NOT NULL, state TEXT NOT NULL, failure_type TEXT NOT NULL DEFAULT 'unknown',
first_seen_at TEXT NOT NULL, last_seen_at TEXT NOT NULL, acked_at TEXT, closed_at TEXT,
error TEXT NOT NULL, output_file TEXT)"""


def incident_image(db):
    return (
        db.execute(
            "SELECT type,name,tbl_name,rootpage,sql FROM sqlite_schema "
            "WHERE lower(tbl_name)='cron_incidents' OR name='idx_cron_incidents_job' "
            "ORDER BY name"
        ).fetchall(),
        db.execute("SELECT * FROM cron_incidents").fetchall(),
    )


@pytest.mark.parametrize(
    "shape", ["extra", "custom", "without", "view", "no-state", "upper-col", "collision"]
)
@pytest.mark.parametrize("before,after", [("0.20.5", "0.20.6"), ("0.21.3", "0.21.4"), ("1.0.1", "1.0.2")])
def test_unsupported_incident_shape_is_not_touched(tmp_path, shape, before, after):
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        ddl = {
            "extra": OLD[:-1] + ", sample TEXT)",
            "custom": OLD.replace("PRIMARY KEY", "PRIMARY KEY COLLATE NOCASE"),
            "without": OLD + " WITHOUT ROWID",
            "view": "CREATE VIEW cron_incidents AS SELECT 'a' AS id, 'job' AS job_id, 'detected' AS state",
            "no-state": OLD.replace(" state TEXT ", " local_state TEXT "),
            "upper-col": OLD[:-1] + ", ALERTED_AT TEXT)",
            "collision": OLD,
        }[shape]
        db.execute(ddl)
        if shape == "collision":
            db.execute("CREATE TABLE local(id TEXT)")
            db.execute("CREATE INDEX idx_cron_incidents_job ON local(id)")
        if shape != "view":
            n = len(db.execute("PRAGMA table_info(cron_incidents)").fetchall())
            db.execute(f"INSERT INTO cron_incidents VALUES ({','.join('?' * n)})", ("sample",) * n)
        old = incident_image(db)
    assert execute(tmp_path, before, after) == [False]
    with closing(sqlite3.connect(path)) as db:
        current = incident_image(db)
        if shape == "upper-col" and after != "0.20.6":
            assert current[1] == old[1]
            assert {r[1] for r in current[0]} - {r[1] for r in old[0]} == {
                "idx_cron_incidents_job",
                "idx_cron_incidents_state",
            }
        else:
            assert current == old
        assert db.execute("SELECT count(*) FROM executions").fetchone() == (0,)


def test_old_incident_table_gains_alerted_at_in_place(tmp_path):
    # v2026.9.21:cron/incidents.py:70-101, ALTER adds only nullable alerted_at.
    path = tmp_path / KEY
    path.parent.mkdir()
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute(OLD)
        db.execute("INSERT INTO cron_incidents VALUES (?,?,?,?,?,?,?,?,?,?,?)", ("sample",) * 11)
    assert execute(tmp_path, "0.21.3", "0.21.4") == [False]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT id, alerted_at FROM cron_incidents").fetchall() == [("sample", None)]


def test_incident_trigger_name_does_not_collide_with_index(tmp_path):
    # SQLite accepts both the trigger and the index declared at v1.0.2:cron/incidents.py:96-103.
    path = tmp_path / KEY
    path.parent.mkdir()
    trigger = "CREATE TRIGGER idx_cron_incidents_job AFTER INSERT ON local BEGIN SELECT 1; END"
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("CREATE TABLE local(id)")
        db.execute(trigger)
    assert execute(tmp_path, "1.0.1", "1.0.2") == [False]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute(
            "SELECT type,sql FROM sqlite_schema WHERE name='idx_cron_incidents_job' ORDER BY type"
        ).fetchall() == [
            ("index", "CREATE INDEX idx_cron_incidents_job ON cron_incidents(job_id)"),
            ("trigger", trigger),
        ]
        assert db.execute("SELECT count(*) FROM executions").fetchone() == (0,)
    assert execute(tmp_path, "1.0.1", "1.0.2") == [True]


def test_incident_index_failure_keeps_committed_prefix(tmp_path, monkeypatch):
    # v2026.8.27:cron/incidents.py:89-128 initializes before entering the caller transaction.
    path = tmp_path / KEY
    path.parent.mkdir()
    path.touch()
    connect = sqlite3.connect

    def deny_last(action, name, *_):
        if action == sqlite3.SQLITE_CREATE_INDEX and name == "idx_cron_incidents_state":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def with_fault(database, *args, **kwargs):
        db = connect(database, *args, **kwargs)
        if isinstance(database, Path) and database != path:
            db.set_authorizer(deny_last)
        return db

    install = discover(tmp_path)
    evidence = detect(install)
    monkeypatch.setattr(sqlite3, "connect", with_fault)
    outcome = run(install, [migration("0.20.5", "0.20.6")], reporter=Mock(spec=Reporter), evidence=evidence)
    assert len(outcome.owed) == 1 and "Left unconverted" in outcome.owed[0].message
    with closing(connect(path)) as db:
        found = {row[0] for row in db.execute("SELECT name FROM sqlite_schema")}
    assert {"executions", "cron_incidents", "idx_cron_incidents_job"} <= found
    assert "idx_cron_incidents_state" not in found
