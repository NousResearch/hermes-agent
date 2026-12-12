"""Tagged execution and incident declarations on partial stores."""

import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.executions_open_memory import Memory
from hermes_upgrade.routines.executions_declared_schema import VARIANTS


@pytest.mark.parametrize("variant", VARIANTS[:2], ids=lambda variant: variant.since)
def test_repairs_missing_indexes_without_touching_rows(variant) -> None:
    with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
        db.execute("CREATE TABLE executions(id TEXT PRIMARY KEY, job_id TEXT, status TEXT, claimed_at TEXT)")
        db.execute("INSERT INTO executions VALUES ('retained', 'job', 'running', 'old timestamp')")
        for _ in range(2):
            state = PassState(
                variant.since,
                Mock(spec=HomeView),
                "cron/executions.db",
                Memory(False, False, False),
                Mock(spec=StepContext),
            )
            assert variant.pending["indexes"](db, state) == (
                not db.execute(
                    "SELECT 1 FROM sqlite_schema WHERE name='idx_executions_job_claimed'"
                ).fetchone()
            )
            for phase in ("base", "indexes", "tail", "incidents"):
                variant.phases[phase](db, state)
                assert not variant.pending[phase](db, state)
            db.row_factory = None
            assert db.execute("SELECT * FROM executions").fetchall() == [
                ("retained", "job", "running", "old timestamp")
            ]
            assert db.execute(
                "SELECT 1 FROM sqlite_schema WHERE name='idx_cron_incidents_job'"
            ).fetchone() == ((1,) if variant.since == "0.20.6" else None)
