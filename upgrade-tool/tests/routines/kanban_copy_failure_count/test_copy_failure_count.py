from unittest.mock import Mock

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.board_open_memory import Memory
from hermes_upgrade.routines.kanban_copy_failure_count import VARIANTS


def test_legacy_rows_settle_without_touching_neighbors(db):
    db.executescript("CREATE TABLE tasks(id, spawn_failures);INSERT INTO tasks VALUES(1, NULL),(2,3);")
    (variant,) = VARIANTS
    state = PassState(variant.since, Mock(spec=HomeView), "kanban.db", Memory(), Mock(spec=StepContext))
    assert variant.pending(db, state)
    variant.run(db, state)
    assert db.execute("SELECT consecutive_failures FROM tasks ORDER BY id").fetchall() == [(0,), (3,)]
    assert not variant.pending(db, state)
    before = db.total_changes, db.execute("PRAGMA schema_version").fetchone()
    variant.run(db, state)
    assert (db.total_changes, db.execute("PRAGMA schema_version").fetchone()) == before
