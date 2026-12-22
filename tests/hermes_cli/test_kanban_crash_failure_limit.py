"""``kanban.failure_limit`` is the budget of every non-success path, mid-run crashes included (#140426).

The dispatcher resolves ``kanban.failure_limit`` and hands it to ``dispatch_once``, which spent it on
spawn failures, stale-claim reclaims and ``recompute_ready`` but not on the crash sweep or the
max-runtime kill: a worker that died mid-run tripped the breaker at ``DEFAULT_FAILURE_LIMIT`` (2)
whatever the config said, with ``gave_up`` reporting ``limit_source: "dispatcher"``. The same tick's
``recompute_ready`` then released the card again (it reads the configured budget), so the board flapped
``blocked``/``ready`` and announced a ``gave_up`` for a card that had retries left.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli.kanban_constants import DEFAULT_FAILURE_LIMIT

LIMIT = DEFAULT_FAILURE_LIMIT + 2


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    kb.init_db()
    return home


def _crash_once(conn, tid, attempt):
    """Claim the card on this host, then let its worker die with exit 1."""
    host = kb._claimer_id().split(":", 1)[0]
    assert kb.claim_task(conn, tid, claimer=f"{host}:w{attempt}") is not None
    pid = 72000 + attempt
    conn.execute("UPDATE tasks SET worker_pid = ? WHERE id = ?", (pid, tid))
    conn.commit()
    kbd._record_worker_exit(pid, 1 << 8)


def _gave_up(conn, tid):
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'gave_up' ORDER BY id DESC LIMIT 1",
        (tid,),
    ).fetchone()
    return json.loads(row["payload"]) if row else None


def _reclaim_tick(conn):
    """The dispatcher's reclaim phase, with the budget ``dispatch_once`` was given."""
    kbd._run_reclaim_phase(
        conn, kbd.DispatchResult(), stale_timeout_seconds=0, failure_limit=LIMIT, reconcile_orphans=False,
    )


def test_a_mid_run_crash_spends_the_dispatcher_failure_limit(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="crashes", assignee="a")
        for attempt in range(LIMIT - 1):
            _crash_once(conn, tid, attempt)
            _reclaim_tick(conn)
            task = kb.get_task(conn, tid)
            assert task.status == "ready", f"crash {attempt + 1} of {LIMIT} blocked the card"
            assert task.consecutive_failures == attempt + 1
            # Not even for a moment: a trip at the default limit is released again by
            # ``recompute_ready`` (which does spend the budget), leaving a false ``gave_up``.
            assert _gave_up(conn, tid) is None, f"crash {attempt + 1} of {LIMIT} gave up"
        _crash_once(conn, tid, LIMIT)
        _reclaim_tick(conn)
        assert kb.get_task(conn, tid).status == "blocked"
        gave_up = _gave_up(conn, tid)
    assert gave_up["effective_limit"] == LIMIT
    assert gave_up["limit_source"] == "dispatcher"


def test_without_a_dispatcher_budget_a_crash_keeps_the_default_limit(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="crashes", assignee="a")
        for attempt in range(DEFAULT_FAILURE_LIMIT):
            _crash_once(conn, tid, attempt)
            kbd.detect_crashed_workers(conn)
        assert kb.get_task(conn, tid).status == "blocked"
        assert _gave_up(conn, tid)["effective_limit"] == DEFAULT_FAILURE_LIMIT


def test_a_task_max_retries_still_wins_over_the_dispatcher_budget(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="crashes", assignee="a", max_retries=1)
        _crash_once(conn, tid, 0)
        kbd.detect_crashed_workers(conn, failure_limit=LIMIT)
        assert kb.get_task(conn, tid).status == "blocked"
        gave_up = _gave_up(conn, tid)
    assert (gave_up["effective_limit"], gave_up["limit_source"]) == (1, "task")


def test_a_max_runtime_kill_spends_the_dispatcher_failure_limit(kanban_home, monkeypatch):
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: True)
    monkeypatch.setattr(kbd, "_pid_alive", lambda _pid: True, raising=False)
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="slow", assignee="a", max_runtime_seconds=1)
        for attempt in range(DEFAULT_FAILURE_LIMIT):
            host = kb._claimer_id().split(":", 1)[0]
            assert kb.claim_task(conn, tid, claimer=f"{host}:w{attempt}") is not None
            conn.execute(
                "UPDATE tasks SET worker_pid = ?, started_at = started_at - 3600, "
                "worker_started_at = NULL WHERE id = ?", (73000 + attempt, tid))
            conn.execute("UPDATE task_runs SET started_at = started_at - 3600 WHERE task_id = ?", (tid,))
            conn.commit()
            assert tid in kbd.enforce_max_runtime(conn, signal_fn=lambda *_: None, failure_limit=LIMIT)
        task = kb.get_task(conn, tid)
    assert task.status == "ready", "a runtime kill tripped the breaker at the default limit"
    assert task.consecutive_failures == DEFAULT_FAILURE_LIMIT
