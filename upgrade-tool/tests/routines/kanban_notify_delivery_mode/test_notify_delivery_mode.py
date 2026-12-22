from unittest.mock import Mock

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.board_open_memory import Memory
from hermes_upgrade.routines.kanban_notify_delivery_mode import VARIANTS


def test_legacy_rows_settle_without_touching_neighbors(db):
    db.executescript(
        "CREATE TABLE kanban_notify_subs(id,platform);"
        "INSERT INTO kanban_notify_subs VALUES(1,'tui'),(2,'slack'),(3,'cli'),(4,'TUI');"
    )
    (variant,) = VARIANTS
    state = PassState(variant.since, Mock(spec=HomeView), "kanban.db", Memory(), Mock(spec=StepContext))
    assert variant.pending(db, state)
    variant.run(db, state)
    assert db.execute("SELECT delivery_mode FROM kanban_notify_subs ORDER BY id").fetchall() == [
        ("notify",),
        ("notify+wake",),
        ("notify+wake",),
        ("notify+wake",),
    ]
    assert not variant.pending(db, state)
    before = db.total_changes, db.execute("PRAGMA schema_version").fetchone()
    variant.run(db, state)
    assert (db.total_changes, db.execute("PRAGMA schema_version").fetchone()) == before
