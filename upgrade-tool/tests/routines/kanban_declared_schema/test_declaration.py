"""Base declarations do not consume first-ADD flags on extant task and subscription tables."""

from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.board_open_memory import Memory
from hermes_upgrade.routines.kanban_declared_schema import VARIANTS


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda variant: variant.since)
def test_appends_only_owned_columns(db, variant):
    db.executescript("""
      CREATE TABLE tasks(id TEXT PRIMARY KEY, title TEXT NOT NULL, status TEXT, assignee TEXT);
      INSERT INTO tasks VALUES('t','example','scheduled','worker');
      CREATE TABLE kanban_notify_subs(task_id TEXT, platform TEXT, chat_id TEXT,
        thread_id TEXT, last_event_id INTEGER);
      INSERT INTO kanban_notify_subs VALUES('t','slack','chat','',19);
    """)
    state = PassState(variant.since, Mock(spec=HomeView), "kanban.db", Memory(), Mock(spec=StepContext))
    assert variant.pending(db, state)
    for phase in ("base", "worker-pid", "tasks", "indexes-notify", "rest"):
        variant.phases[phase](db, state)
    assert not variant.pending(db, state)
    tasks = {r[1] for r in db.execute("PRAGMA table_info(tasks)")}
    subs = {r[1] for r in db.execute("PRAGMA table_info(kanban_notify_subs)")}
    assert {"consecutive_failures", "last_failure_error", "scheduled_until"}.isdisjoint(tasks)
    assert "delivery_mode" not in subs
    assert ("completion_contract" in tasks) == (variant.since != "0.20.1")
    assert ("last_ping_event_id" in subs) == (variant.since != "0.20.1")
    assert db.execute("SELECT last_event_id FROM kanban_notify_subs").fetchone() == (19,)
    if "last_ping_event_id" in subs:
        assert db.execute("SELECT last_ping_event_id FROM kanban_notify_subs").fetchone() == (0,)
