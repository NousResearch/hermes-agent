"""Synthesis copies historical fields but doesn't consult PID liveness."""

from dataclasses import replace
from datetime import UTC, datetime
from unittest.mock import Mock

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.board_open_memory import Memory
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.routines.kanban_synthesize_running_run import VARIANTS


def test_links_running_attempt_and_keeps_other_rows(db):
    db.executescript("""
      CREATE TABLE tasks(id, assignee, claim_lock, claim_expires, worker_pid, max_runtime_seconds,
        last_heartbeat_at, started_at, current_run_id, status);
      CREATE TABLE task_runs(id INTEGER PRIMARY KEY AUTOINCREMENT, task_id, profile, status, claim_lock,
        claim_expires, worker_pid, max_runtime_seconds, last_heartbeat_at, started_at, outcome, ended_at);
      INSERT INTO tasks VALUES ('old','work','lock',1,27,70,2,0,NULL,'running'),
                               ('other',NULL,NULL,NULL,NULL,NULL,NULL,0,NULL,'ready'),
                               ('already',NULL,NULL,NULL,NULL,NULL,NULL,0,89,'running');
    """)
    (variant,) = VARIANTS
    machine = replace(Machine.current(), now=lambda: datetime(1970, 1, 2, tzinfo=UTC))
    home = Mock(spec=HomeView)
    home.info.return_value = None  # The routine fixture is not backed by a published file.
    state = PassState("0.20.1", home, "kanban.db", Memory(), Mock(spec=StepContext), machine)
    assert variant.pending(db, state)
    variant.run(db, state)
    assert db.execute(
        "SELECT id, task_id, profile, claim_lock, claim_expires, worker_pid, max_runtime_seconds, "
        "last_heartbeat_at, started_at, status FROM task_runs"
    ).fetchone() == (
        1,
        "old",
        "work",
        "lock",
        1,
        27,
        70,
        2,
        86400,
        "running",
    )
    assert dict(db.execute("SELECT id,current_run_id FROM tasks")) == {"old": 1, "other": None, "already": 89}
    assert not variant.pending(db, state)
