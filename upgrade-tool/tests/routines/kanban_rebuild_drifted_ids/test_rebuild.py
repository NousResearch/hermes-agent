"""ID types, retained cursor and metadata, and the tagged attachment drop."""

import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.board_open_memory import Memory
from hermes_upgrade.routines.kanban_rebuild_drifted_ids import VARIANTS


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda variant: variant.since)
def test_drifted_ids_and_cast_cursors(db, variant):
    db.executescript("""
      CREATE TABLE task_events(id TEXT PRIMARY KEY, task_id TEXT, kind TEXT,
        payload TEXT, created_at INTEGER, retired_column TEXT);
      INSERT INTO task_events VALUES('e-9','t','first','keep',0,'drop'),
        ('e-10','t','second','retain',1,'drop');
      CREATE TABLE kanban_notify_subs(task_id, platform, chat_id, thread_id, created_at,
        user_id_alt, delivery_mode, last_event_id TEXT);
      INSERT INTO kanban_notify_subs VALUES('t','slack','a','',0,'alt','notify', '17'),
        ('t','slack','b','',0,NULL,'notify+wake','abc'), ('t','tui','c','',0,NULL,'notify',NULL);
    """)
    if variant.since != "0.20.1":
        db.execute("ALTER TABLE kanban_notify_subs ADD COLUMN last_ping_event_id INTEGER DEFAULT 21")
    state = PassState(variant.since, Mock(spec=HomeView), "kanban.db", Memory(), Mock(spec=StepContext))
    assert variant.pending(db, state)
    with sqlitex.transaction(db):
        variant.run(db, state)
    assert not variant.pending(db, state)
    assert db.execute("SELECT id,kind,payload FROM task_events ORDER BY id").fetchall() == [
        (1, "first", "keep"),
        (2, "second", "retain"),
    ]
    assert db.execute(
        "SELECT chat_id,last_event_id,delivery_mode,user_id_alt FROM kanban_notify_subs ORDER BY chat_id"
    ).fetchall() == [
        ("a", 17, "notify", "alt"),
        ("b", 0, "notify+wake", None),
        ("c", 0, "notify", None),
    ]
    if variant.since != "0.20.1":
        assert db.execute("SELECT DISTINCT last_ping_event_id FROM kanban_notify_subs").fetchall() == [(21,)]
    assert sqlitex.index_exists(db, "idx_events_run")
    assert not sqlitex.has_column(db, "task_events", "retired_column")


def test_tagged_rebuild_drops_attached_trigger(db):
    db.executescript("""
      CREATE TABLE task_events(id TEXT PRIMARY KEY, task_id TEXT, kind TEXT,
        payload TEXT, created_at INTEGER);
      CREATE TABLE task_comments(id TEXT PRIMARY KEY, task_id TEXT, author TEXT,
        body TEXT, created_at INTEGER);
      CREATE TRIGGER custom_trigger AFTER UPDATE ON task_comments BEGIN SELECT 1; END;
      INSERT INTO task_events VALUES('e','t','event','keep',0);
      INSERT INTO task_comments VALUES('c','t','a','keep',0);
    """)
    variant = VARIANTS[0]
    state = PassState(variant.since, Mock(spec=HomeView), "kanban.db", Memory(), Mock(spec=StepContext))
    with sqlitex.transaction(db):
        variant.run(db, state)
    assert not variant.pending(db, state)
    assert db.execute("SELECT id FROM task_events").fetchone() == (1,)
    assert not sqlitex.trigger_exists(db, "custom_trigger")


@pytest.mark.parametrize("extra", ["index", "stock-name", "view", "check"])
def test_rebuild_matches_tagged_sql_with_attachments(db, extra):
    attachment = {
        "index": "CREATE INDEX personal ON task_events(payload);",
        "stock-name": "CREATE INDEX idx_events_task ON task_events(payload);",
        "view": "CREATE VIEW harmless AS SELECT 'task_events_legacy' AS note;",
        "check": "",
    }[extra]
    check = " CHECK (payload != 'no')" if extra == "check" else ""
    source = f"""
      CREATE TABLE task_events(id TEXT PRIMARY KEY, task_id TEXT NOT NULL, run_id INTEGER,
        kind TEXT NOT NULL, payload TEXT{check}, created_at INTEGER NOT NULL);
      INSERT INTO task_events VALUES('1','t',NULL,'promoted','yes',7);
      {attachment}
    """
    db.executescript(source)
    with closing(sqlite3.connect(":memory:", autocommit=True)) as oracle:
        oracle.executescript(source)
        # v1.0.2:hermes_cli/kanban_db_connect.py:1112-1120,1192-1216, specialized to this fixture.
        oracle.executescript("""
          BEGIN IMMEDIATE;
          ALTER TABLE task_events RENAME TO task_events_legacy;
          CREATE TABLE task_events ( id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL,
            run_id INTEGER, kind TEXT NOT NULL, payload TEXT, created_at INTEGER NOT NULL);
          INSERT INTO task_events (task_id,run_id,kind,payload,created_at)
            SELECT task_id,run_id,kind,payload,created_at FROM task_events_legacy;
          DROP TABLE task_events_legacy;
          CREATE INDEX idx_events_task ON task_events(task_id, created_at);
          CREATE INDEX idx_events_run ON task_events(run_id, id);
          COMMIT;
        """)
        variant = VARIANTS[-1]
        state = PassState("1.0.2", Mock(spec=HomeView), "kanban.db", Memory(), Mock(spec=StepContext))
        with sqlitex.transaction(db):
            variant.run(db, state)
        for query in ("SELECT * FROM task_events", "SELECT name,sql FROM sqlite_schema ORDER BY name"):
            # SQLite preserves SQL whitespace from the CREATE statement.
            assert [
                tuple(" ".join(v.split()) if isinstance(v, str) else v for v in row)
                for row in db.execute(query)
            ] == [
                tuple(" ".join(v.split()) if isinstance(v, str) else v for v in row)
                for row in oracle.execute(query)
            ]
