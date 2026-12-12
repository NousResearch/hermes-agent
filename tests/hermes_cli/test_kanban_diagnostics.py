"""Tests for hermes_cli.kanban_diagnostics — rule-engine that produces
structured distress signals (diagnostics) for kanban tasks.

These tests exercise each rule in isolation using minimal in-memory
task/event/run fixtures (no DB) plus a few integration-style cases
that round-trip through the real kanban_db to make sure the rule
engine works on sqlite3.Row objects as well as dataclasses.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_diagnostics as kd


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _task(**overrides):
    base = {
        "id": "t_demo00",
        "title": "demo task",
        "assignee": "demo",
        "status": "ready",
        "consecutive_failures": 0,
        "last_failure_error": None,
    }
    base.update(overrides)
    return base


def _event(kind, ts=None, **payload):
    return {
        "kind": kind,
        "created_at": int(ts if ts is not None else time.time()),
        "payload": payload or None,
    }


def _run(outcome="completed", run_id=1, error=None):
    return {
        "id": run_id,
        "outcome": outcome,
        "error": error,
    }


# ---------------------------------------------------------------------------
# Each rule — positive + negative + clearing
# ---------------------------------------------------------------------------
















def test_running_with_open_parents_fires_only_while_running():
    """A running card whose parent is not terminal is flagged; the same graph
    on a ready/todo card (the gate is holding it) and a done parent are not."""
    graph = {"parents": [{"id": "t_parent", "title": "p", "status": "todo"}], "children": []}
    diags = kd.compute_task_diagnostics(_task(status="running", started_at=100), [], [], graph=graph)
    assert [d.kind for d in diags] == ["running_with_open_parents"]
    assert diags[0].data["open_parents"] == [{"id": "t_parent", "status": "todo"}]
    assert "hermes kanban unlink t_parent t_demo00" in diags[0].actions[0].payload["command"]
    assert kd.compute_task_diagnostics(_task(status="todo"), [], [], graph=graph) == []
    done_graph = {"parents": [{"id": "t_parent", "title": "p", "status": "done"}], "children": []}
    assert kd.compute_task_diagnostics(_task(status="running"), [], [], graph=done_graph) == []


def test_stuck_in_blocked_fires_past_threshold():
    now = int(time.time())
    task = _task(status="blocked")
    events = [
        _event("blocked", ts=now - 3600 * 48, reason="needs approval"),
    ]
    diags = kd.compute_task_diagnostics(
        task, events, [], now=now,
    )
    assert len(diags) == 1
    d = diags[0]
    assert d.kind == "stuck_in_blocked"
    assert d.severity == "warning"
    assert d.data["age_hours"] >= 48








# ---------------------------------------------------------------------------
# Severity sorting
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Integration — runs through real kanban_db so sqlite.Row fields work
# ---------------------------------------------------------------------------


def test_engine_works_on_sqlite_row_objects(kanban_home):
    """Regression: the rule functions must handle sqlite3.Row (which
    supports mapping access but not attribute access and isn't a dict)
    as well as dataclass Task / plain dict. The API layer passes Row
    objects directly.
    """
    conn = kbc.connect()
    try:
        parent = kb.create_task(conn, title="p", assignee="w")
        real = kb.create_task(conn, title="r", assignee="x", created_by="w")
        with pytest.raises(kb.HallucinatedCardsError):
            kb.complete_task(
                conn, parent,
                summary="with phantom", created_cards=[real, "t_deadbeef1"],
            )
        # Pull Row objects the way the API helper does.
        row = conn.execute(
            "SELECT * FROM tasks WHERE id = ?", (parent,),
        ).fetchone()
        events = list(conn.execute(
            "SELECT * FROM task_events WHERE task_id = ? ORDER BY id",
            (parent,),
        ).fetchall())
        runs = list(conn.execute(
            "SELECT * FROM task_runs WHERE task_id = ? ORDER BY id",
            (parent,),
        ).fetchall())
        diags = kd.compute_task_diagnostics(row, events, runs)
        assert len(diags) == 1
        assert diags[0].kind == "hallucinated_cards"
        assert "t_deadbeef1" in diags[0].data["phantom_ids"]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Error-tolerance: a broken rule shouldn't 500 the whole compute call
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# stranded_in_ready
#
# Surfaces ready tasks that nobody has claimed within the threshold.
# Identity-agnostic by design: catches typo'd assignees, deleted profiles,
# down external worker pools, and misconfigured dispatchers in one rule.
# ---------------------------------------------------------------------------


def test_stranded_in_ready_fires_when_age_exceeds_threshold():
    """Default threshold = 30 min. A ready task promoted 45 min ago
    with no claim should fire as a warning."""
    now = 100_000
    task = _task(status="ready", assignee="demo", claim_lock=None)
    # 45 min = 2700s, threshold = 1800s.
    events = [_event("created", ts=now - 45 * 60)]
    diags = kd.compute_task_diagnostics(task, events, [], now=now)
    stranded = [d for d in diags if d.kind == "stranded_in_ready"]
    assert len(stranded) == 1
    assert stranded[0].severity == "warning"
    assert stranded[0].data["age_seconds"] == 45 * 60
    assert stranded[0].data["assignee"] == "demo"




# ---------------------------------------------------------------------------
# triage_aux_unavailable rule — auto-decompose aware
# ---------------------------------------------------------------------------


def _triage_task():
    return _task(id="t_triage1", status="triage")








def test_severity_at_or_above_uses_threshold_semantics():
    assert kd.severity_at_or_above("warning", "warning") is True
    assert kd.severity_at_or_above("error", "warning") is True
    assert kd.severity_at_or_above("critical", "warning") is True
    assert kd.severity_at_or_above("critical", "error") is True
    assert kd.severity_at_or_above("warning", "error") is False
    assert kd.severity_at_or_above("error", "critical") is False
    assert kd.severity_at_or_above("mystery", "warning") is False
    assert kd.severity_at_or_above("warning", None) is True


# ---------------------------------------------------------------------------
# respawn_guarded_by_pr rule — the dispatcher's own suppression, attributed
# ---------------------------------------------------------------------------


def _guard_events(start: int, count: int, reason: str = "active_pr") -> list[dict]:
    return [_event("respawn_guarded", ts=start + 60 * i, reason=reason) for i in range(count)]


def test_respawn_guarded_by_pr_reports_the_rearm_count():
    """A ready card the dispatcher keeps declining with ``active_pr`` is a
    stranding signal; the count since the last handoff is what tells an operator
    whether a lift happened and re-armed (#measured: 98k such events across five
    live boards)."""
    now = 1_000_000
    lifted = now - 4 * 3600
    # Seven declined ticks spanning 3h, the newest one a minute ago: the card is
    # still parked (a stale episode clears).
    ticks = [now - 3 * 3600, now - 2 * 3600, now - 3600, now - 1800,
             now - 900, now - 300, now - 60]
    events = [_event("assigned", ts=lifted, assignee="engineer", **{"from": "project-manager"})]
    events += [_event("respawn_guarded", ts=ts, reason="active_pr") for ts in ticks]

    diags = [d for d in kd.compute_task_diagnostics(
        _task(status="ready", claim_lock=None), events, [], now=now,
    ) if d.kind == "respawn_guarded_by_pr"]

    assert len(diags) == 1
    diag = diags[0]
    assert diag.severity == "critical"  # held 3h
    assert diag.count == 7
    assert diag.data["rearm_count"] == 7
    assert diag.first_seen_at == now - 3 * 3600
    assert diag.last_seen_at == now - 60
    commands = " ".join(a.payload.get("command", "") for a in diag.actions)
    assert "hermes kanban reassign t_demo00 project-manager" in commands
    # The chain hands the card back to its own assignee.
    assert "hermes kanban reassign t_demo00 demo" in commands


def test_respawn_guarded_by_pr_clears_after_a_handoff_lifts_it():
    """The lift the PM applies drops the last guard event behind the handoff, so
    the rule auto-clears instead of pinning a stale diagnosis."""
    now = 1_000_000
    events = _guard_events(now - 3600, 5)
    events.append(_event("assigned", ts=now - 60, assignee="engineer", **{"from": "project-manager"}))

    diags = [d for d in kd.compute_task_diagnostics(
        _task(status="ready", claim_lock=None), events, [], now=now,
    ) if d.kind == "respawn_guarded_by_pr"]
    assert diags == []


def test_respawn_guarded_by_pr_ignores_other_reasons_claimed_cards_and_stale_ticks():
    """Only the live ``active_pr`` suppression on an unclaimed card is a signal:
    another guard reason is a different fix, a claimed card is being worked on,
    and a guard event minutes stale means the dispatcher already moved on."""
    now = 1_000_000
    for task, events in (
        (_task(status="ready", claim_lock=None), _guard_events(now - 120, 3, reason="blocker_auth")),
        (_task(status="running", claim_lock="srv1:1"), _guard_events(now - 120, 3)),
        (_task(status="ready", claim_lock=None), _guard_events(now - 3600, 3)),
    ):
        diags = [d for d in kd.compute_task_diagnostics(task, events, [], now=now)
                 if d.kind == "respawn_guarded_by_pr"]
        assert diags == []
