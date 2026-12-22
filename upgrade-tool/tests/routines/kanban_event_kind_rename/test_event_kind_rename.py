from unittest.mock import Mock

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.board_open_memory import Memory
from hermes_upgrade.routines.kanban_event_kind_rename import VARIANTS


def test_legacy_rows_settle_without_touching_neighbors(db):
    db.executescript(
        "CREATE TABLE task_events(id, kind, payload);"
        "INSERT INTO task_events VALUES(1,'ready','priority'),(2,'priority','ready'),"
        "(3,'spawn_auto_blocked','ready'),(4,'Ready','ready');"
    )
    (variant,) = VARIANTS
    state = PassState(variant.since, Mock(spec=HomeView), "kanban.db", Memory(), Mock(spec=StepContext))
    assert variant.pending(db, state)
    variant.run(db, state)
    assert db.execute("SELECT kind,payload FROM task_events ORDER BY id").fetchall() == [
        ("promoted", "priority"),
        ("reprioritized", "ready"),
        ("gave_up", "ready"),
        ("Ready", "ready"),
    ]
    assert not variant.pending(db, state)
    before = db.total_changes, db.execute("PRAGMA schema_version").fetchone()
    variant.run(db, state)
    assert (db.total_changes, db.execute("PRAGMA schema_version").fetchone()) == before
