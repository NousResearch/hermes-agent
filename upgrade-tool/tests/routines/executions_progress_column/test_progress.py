"""The new nullable field never fabricates a heartbeat for a running row."""

import sqlite3
from contextlib import closing
from unittest.mock import Mock

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.executions_open_memory import Memory
from hermes_upgrade.routines.executions_progress_column.since_0_21_6 import pending, run


def test_progress_column_keeps_running_row_and_existing_heartbeat() -> None:
    state = PassState(
        "0.21.6",
        Mock(spec=HomeView),
        "cron/executions.db",
        Memory(False, False, False),
        Mock(spec=StepContext),
    )
    with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
        db.execute("CREATE TABLE executions(id TEXT, status TEXT)")
        db.execute("INSERT INTO executions VALUES ('retained', 'running')")
        assert pending(db, state)
        run(db, state)
        assert db.execute("SELECT progress_at FROM executions").fetchall() == [(None,)]
        db.execute("UPDATE executions SET progress_at='existing'")
        assert not pending(db, state)
        run(db, state)
        assert db.execute("SELECT * FROM executions").fetchall() == [("retained", "running", "existing")]
