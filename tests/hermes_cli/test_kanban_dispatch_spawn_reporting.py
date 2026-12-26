"""A dispatch tick that really started a worker must report it in ``spawned[]``.

``hermes kanban dispatch --json`` prints ``"spawned": [...]`` from
``DispatchResult.spawned``, and both the CLI's "dispatcher stuck" warning and the
gateway's "0 workers spawned" warning read that same list to decide whether the
dispatcher is making progress. So a tick that started a worker but reported an
empty ``spawned[]`` looks exactly like a dispatcher that started nothing.

The worker is started by the spawn seam (``spawn_fn`` / ``_default_spawn``). What
happens *after* it returns -- persisting the pid, firing the lifecycle hook -- is
bookkeeping about a worker that is already running. When that bookkeeping fails
(locked board, torn-extend row, a hook that raises), the old code booked the whole
tick as a failed spawn: the card went back to ``ready`` with its claim released,
and the worker that was already running the card was left orphaned while the board
claimed nothing had started.

The worker process is real and the card is really claimed at that point, so the
tick must report the spawn and must leave the card claimed. The worker adopts its
own pid through ``adopt_worker_pid`` if the dispatcher died before persisting it,
so a failed pid write is recoverable; a released claim is not.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def worker_profile():
    from hermes_cli.profiles import create_profile

    create_profile("worker", no_alias=True, no_skills=True, seed_model=False)
    return "worker"


def _spawn_starts_a_worker(task, workspace, board=None):
    """Stand-in for ``_default_spawn``: really start a worker and report its pid."""
    return os.getpid()


def test_a_tick_that_started_a_worker_reports_it_even_when_the_pid_write_fails(
    kanban_home, worker_profile, monkeypatch
):
    """The pid write is bookkeeping about an already-running worker: the tick must still
    report the spawn, and the card must stay claimed so a second worker cannot pick
    it up while the first one is running it."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", assignee="worker")

    def pid_write_fails(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(kbd, "_set_worker_pid", pid_write_fails)

    with kbc.connect() as conn:
        result = kbd.dispatch_once(
            conn, spawn_fn=_spawn_starts_a_worker, failure_limit=5
        )
        row = conn.execute(
            "SELECT status, claim_lock, worker_pid, consecutive_failures FROM tasks WHERE id = ?",
            (tid,),
        ).fetchone()
        outcomes = [
            r["outcome"]
            for r in conn.execute(
                "SELECT outcome FROM task_runs WHERE task_id = ?", (tid,)
            )
        ]

    assert [t for t, _who, _ws in result.spawned] == [tid], (
        "a tick that started a worker must report it in spawned[]"
    )
    assert row["status"] == "running", (
        "the card is being worked on by a live worker; it must not go back to ready"
    )
    assert row["claim_lock"], "the live worker's claim must not be released"
    assert row["consecutive_failures"] == 0, (
        "the worker started: the card did not fail and must not burn its retry budget"
    )
    assert "spawn_failed" not in outcomes, (
        "a failed pid write is not a failed spawn; the worker is running"
    )


def test_a_tick_whose_worker_never_started_is_not_reported_as_spawned(
    kanban_home, worker_profile, monkeypatch
):
    """The other half of the contract: a spawn that really failed is still a failed
    spawn -- nothing was started, so nothing is reported and the card is released."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", assignee="worker")

    def spawn_fails(task, workspace, board=None):
        raise RuntimeError("no worker for you")

    with kbc.connect() as conn:
        result = kbd.dispatch_once(conn, spawn_fn=spawn_fails, failure_limit=5)
        row = conn.execute(
            "SELECT status, claim_lock, consecutive_failures FROM tasks WHERE id = ?",
            (tid,),
        ).fetchone()
        outcomes = [
            r["outcome"]
            for r in conn.execute(
                "SELECT outcome FROM task_runs WHERE task_id = ?", (tid,)
            )
        ]

    assert result.spawned == [], "no worker started, so no spawn may be reported"
    assert row["status"] == "ready", "a card whose spawn failed goes back to the queue"
    assert row["claim_lock"] is None
    assert row["consecutive_failures"] == 1
    assert outcomes == ["spawn_failed"]


def test_a_started_worker_is_reported_even_when_the_lifecycle_hook_raises(
    kanban_home, worker_profile, monkeypatch
):
    """The spawn hook is an observer: its failure says nothing about the worker."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", assignee="worker")

    def hook_raises(*args, **kwargs):
        raise RuntimeError("hook exploded")

    monkeypatch.setattr(kb, "_fire_worker_spawned_hook", hook_raises)

    with kbc.connect() as conn:
        result = kbd.dispatch_once(
            conn, spawn_fn=_spawn_starts_a_worker, failure_limit=5
        )
        row = conn.execute(
            "SELECT status, claim_lock FROM tasks WHERE id = ?", (tid,)
        ).fetchone()

    assert [t for t, _who, _ws in result.spawned] == [tid]
    assert row["status"] == "running"
    assert row["claim_lock"]
