"""Exercise the tagged ALTER with retained user data and a duplicate ALTER."""

import sqlite3
from contextlib import closing
from unittest.mock import Mock

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.executions_open_memory import Memory
from hermes_upgrade.routines.executions_handoff_columns import VARIANTS


def test_alter_retains_rows() -> None:
    (variant,) = VARIANTS
    state = PassState(
        "0.21.1",
        Mock(spec=HomeView),
        "cron/executions.db",
        Memory(False, False, False),
        Mock(spec=StepContext),
    )
    with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
        db.execute("CREATE TABLE executions(id TEXT, handoff_pending INTEGER NOT NULL DEFAULT 0)")
        db.execute("INSERT INTO executions VALUES ('claimed', 1)")
        assert variant.pending(db, state)
        variant.run(db, state)
        variant.run(db, state)
        assert not variant.pending(db, state)
        assert db.execute("SELECT * FROM executions").fetchall() == [("claimed", 1, None)]
