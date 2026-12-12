"""Exercise the tagged ALTER with retained user data and a duplicate ALTER."""

import sqlite3
from contextlib import closing
from unittest.mock import Mock

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.executions_open_memory import Memory
from hermes_upgrade.routines.executions_delivery_outcome import VARIANTS


def test_alter_retains_rows() -> None:
    (variant,) = VARIANTS
    state = PassState(
        "0.21.2",
        Mock(spec=HomeView),
        "cron/executions.db",
        Memory(False, False, False),
        Mock(spec=StepContext),
    )
    with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
        db.execute("CREATE TABLE executions(id TEXT, error TEXT)")
        db.execute("INSERT INTO executions VALUES ('done', 'retained error')")
        assert variant.pending(db, state)
        variant.run(db, state)
        variant.run(db, state)
        assert not variant.pending(db, state)
        assert db.execute("SELECT * FROM executions").fetchall() == [("done", "retained error", None)]
