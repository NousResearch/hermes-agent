"""The completion-policy seam: consulted before ``complete_task`` writes.

A policy is an ordinary plugin hook (``kanban_task_completing``); these tests
register a real callback on the plugin manager, so they exercise the seam and
its dispatch: absent means the old behaviour, allow closes, refuse leaves the
task row byte-for-byte unchanged and puts the reason on the exception.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.plugins import get_plugin_manager

POLICY = "kanban_task_completing"
_SNAPSHOT = (
    "status", "result", "completed_at", "claim_lock", "claim_expires",
    "worker_pid", "current_run_id",
)


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    with kbc.connect() as c:
        yield c


@pytest.fixture
def policies():
    """Register callbacks on the real manager; restore the registry afterwards."""
    manager = get_plugin_manager()
    saved = {hook: list(callbacks) for hook, callbacks in manager._hooks.items()}
    try:
        yield manager
    finally:
        manager._hooks = saved


def _snapshot(conn, task_id):
    row = conn.execute(
        f"SELECT {', '.join(_SNAPSHOT)} FROM tasks WHERE id = ?", (task_id,)
    ).fetchone()
    return {key: row[key] for key in _SNAPSHOT}


def _register(policies, verdict):
    """Make ``verdict`` the policy's return; return the payloads it received."""
    seen: list[dict] = []

    def _policy(**kwargs):
        seen.append(kwargs)
        return verdict

    policies._hooks.setdefault(POLICY, []).append(_policy)
    return seen


def test_no_policy_registered_completion_is_unchanged(conn):
    """No subscriber: the seam is a registry lookup, not a new gate."""
    tid = kb.create_task(conn, title="no policy")
    before = _snapshot(conn, tid)

    assert kb.complete_task(conn, tid, result="shipped") is True

    task = kb.get_task(conn, tid)
    assert task.status == "done"
    assert task.result == "shipped"
    assert before["status"] != "done"


def test_policy_allow_completes(conn, policies):
    seen = _register(policies, {"action": "allow", "reason": "evidence ok"})
    tid = kb.create_task(conn, title="allowed")
    status_before = kb.get_task(conn, tid).status

    assert kb.complete_task(conn, tid, result="shipped", metadata={"pr": 7}) is True

    task = kb.get_task(conn, tid)
    assert task.status == "done"
    assert task.result == "shipped"
    assert len(seen) == 1
    assert seen[0]["task_id"] == tid
    assert seen[0]["status"] == status_before
    assert seen[0]["result"] == "shipped"
    assert seen[0]["metadata"] == {"pr": 7}
    assert seen[0]["force"] is False


def test_policy_refusal_keeps_card_unchanged_and_surfaces_reason(conn, policies):
    _register(policies, {"action": "refuse", "reason": "no linked PR"})
    tid = kb.create_task(conn, title="refused")
    before = _snapshot(conn, tid)

    with pytest.raises(kb.CompletionRefusedError) as excinfo:
        kb.complete_task(conn, tid, result="shipped")

    assert excinfo.value.task_id == tid
    assert excinfo.value.reason == "no linked PR"
    assert "no linked PR" in str(excinfo.value)
    assert _snapshot(conn, tid) == before
    completed_events = conn.execute(
        "SELECT COUNT(*) AS n FROM task_events WHERE task_id = ? AND kind = 'completed'",
        (tid,),
    ).fetchone()["n"]
    assert completed_events == 0


def test_policy_refusal_accepts_a_plain_false(conn, policies):
    """A policy need not spell a dict; ``False`` is a refusal, not a silent allow."""
    _register(policies, False)
    tid = kb.create_task(conn, title="refused bare")

    with pytest.raises(kb.CompletionRefusedError, match="refused without a reason"):
        kb.complete_task(conn, tid, result="shipped")

    assert kb.get_task(conn, tid).status != "done"


def test_policy_crash_fails_closed(conn, policies):
    """A gate that cannot decide must refuse rather than allow by default."""

    def _boom(**kwargs):
        raise RuntimeError("policy exploded")

    policies._hooks.setdefault(POLICY, []).append(_boom)
    tid = kb.create_task(conn, title="crashing policy")
    before = _snapshot(conn, tid)

    with pytest.raises(kb.CompletionRefusedError, match="policy exploded"):
        kb.complete_task(conn, tid, result="shipped")

    assert _snapshot(conn, tid) == before
