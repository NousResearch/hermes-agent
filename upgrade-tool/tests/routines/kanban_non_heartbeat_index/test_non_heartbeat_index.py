from unittest.mock import Mock

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.board_open_memory import Memory
from hermes_upgrade.routines.kanban_non_heartbeat_index import VARIANTS


def test_legacy_rows_settle_without_touching_neighbors(db):
    db.executescript(
        "CREATE TABLE task_events(id INTEGER PRIMARY KEY, task_id, kind);"
        "INSERT INTO task_events VALUES(1,'t','heartbeat'),(2,'t','promoted');"
    )
    (variant,) = VARIANTS
    state = PassState(variant.since, Mock(spec=HomeView), "kanban.db", Memory(), Mock(spec=StepContext))
    assert variant.pending(db, state)
    variant.run(db, state)
    assert db.execute(
        "SELECT id FROM task_events INDEXED BY idx_events_non_heartbeat WHERE kind != 'heartbeat'"
    ).fetchall() == [(2,)]
    assert not variant.pending(db, state)
    before = db.total_changes, db.execute("PRAGMA schema_version").fetchone()
    variant.run(db, state)
    assert (db.total_changes, db.execute("PRAGMA schema_version").fetchone()) == before
