"""Tests for kanban lifecycle plugin hooks.

Verifies that claim/complete/block transitions fire the
kanban_task_claimed / kanban_task_completed / kanban_task_blocked plugin
hooks AFTER the board DB change is committed, with the documented kwargs,
and that a misbehaving hook callback never breaks the transition.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.plugins import VALID_HOOKS, get_plugin_manager


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def captured_hooks(monkeypatch):
    """Register capturing callbacks for the three kanban lifecycle hooks.

    Patches the plugin manager's _hooks dict directly (the same registry
    invoke_hook reads) and restores it afterward.
    """
    mgr = get_plugin_manager()
    events: list[tuple[str, dict]] = []
    saved = {k: list(v) for k, v in mgr._hooks.items()}
    for hook in ("kanban_task_claimed", "kanban_task_completed", "kanban_task_blocked"):
        mgr._hooks.setdefault(hook, []).append(
            lambda _h=hook, **kw: events.append((_h, kw))
        )
    try:
        yield events
    finally:
        mgr._hooks = saved




def test_claim_fires_hook(kanban_home, captured_hooks):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="t", assignee="worker")
        claimed = kb.claim_task(conn, tid)
        assert claimed is not None
    finally:
        conn.close()
    fired = [e for e in captured_hooks if e[0] == "kanban_task_claimed"]
    assert len(fired) == 1
    kw = fired[0][1]
    assert kw["task_id"] == tid
    assert kw["assignee"] == "worker"
    assert "profile_name" in kw
    assert kw["run_id"] is not None


@pytest.mark.parametrize(("kind", "status", "event"), [
    ("dependency", "todo", "dependency_wait"),
    ("needs_input", "blocked", "blocked"),  # control: always post-commit
])
def test_block_hook_runs_after_commit_with_write_lock_free(
    kanban_home, captured_hooks, kind, status, event,
):
    """Every block kind fires kanban_task_blocked after its txn commits: a
    second connection sees the transition and can take the write lock."""
    db_path = kb.kanban_db_path()
    seen = []

    def _probe(**_kw):
        other = sqlite3.connect(str(db_path), timeout=0, isolation_level=None)
        try:
            row = other.execute("SELECT status FROM tasks WHERE id = ?", (tid,)).fetchone()
            last = other.execute(
                "SELECT kind FROM task_events WHERE task_id = ? ORDER BY id DESC LIMIT 1", (tid,),
            ).fetchone()
            try:
                other.execute("BEGIN IMMEDIATE")
                other.execute("ROLLBACK")
                lock = "free"
            except sqlite3.OperationalError as exc:
                lock = str(exc)
            seen.append((row[0], last[0], lock))
        finally:
            other.close()

    get_plugin_manager()._hooks["kanban_task_blocked"].append(_probe)
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="child", assignee="worker")
        kb.link_tasks(conn, parent_id=kb.create_task(conn, title="parent"), child_id=tid)
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (tid,))
        assert kb.block_task(conn, tid, reason="waiting", kind=kind)
    finally:
        conn.close()
    assert seen == [(status, event, "free")]


def test_misbehaving_hook_does_not_break_transition(kanban_home, monkeypatch):
    """A hook callback that raises must not break the board transition."""
    mgr = get_plugin_manager()
    saved = {k: list(v) for k, v in mgr._hooks.items()}

    def _boom(**kw):
        raise RuntimeError("plugin exploded")

    mgr._hooks.setdefault("kanban_task_completed", []).append(_boom)
    try:
        conn = kbc.connect()
        try:
            tid = kb.create_task(conn, title="t", assignee="worker")
            kb.claim_task(conn, tid)
            # Despite the raising hook, completion succeeds and persists.
            assert kb.complete_task(conn, tid, summary="ok") is True
            assert kb.get_task(conn, tid).status == "done"
        finally:
            conn.close()
    finally:
        mgr._hooks = saved


def _completed_hooks(events):
    return [event for event in events if event[0] == "kanban_task_completed"]


def test_completed_hook_fires_before_cleanup_blocks(kanban_home, captured_hooks, monkeypatch):
    """The hook runs after done is durable and before workspace cleanup.

    A cleanup that blocks (or is later abandoned) must not be what the hook
    waits on. A second fire while cleanup is still blocked is a no-op.
    """
    from hermes_cli.kanban_db_workspace import abandon_kanban_complete

    entered = threading.Event()
    release = threading.Event()
    seen = []

    def _block(_conn, _task_id):
        entered.set()
        assert release.wait(5)

    def _probe(**kw):
        other = sqlite3.connect(str(kb.kanban_db_path()), timeout=0, isolation_level=None)
        try:
            row = other.execute("SELECT status FROM tasks WHERE id = ?", (kw["task_id"],)).fetchone()
            try:
                other.execute("BEGIN IMMEDIATE")
                other.execute("ROLLBACK")
                lock = "free"
            except sqlite3.OperationalError as exc:
                lock = str(exc)
            seen.append((row[0], lock))
        finally:
            other.close()

    get_plugin_manager()._hooks["kanban_task_completed"].append(_probe)
    monkeypatch.setattr(kb, "_cleanup_workspace", _block)
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="t", assignee="worker")
        kb.claim_task(conn, tid)
    finally:
        conn.close()

    outcome = {}

    def _run():
        worker = kbc.connect()
        try:
            outcome["ok"] = kb.complete_task(worker, tid, summary="shipped")
        finally:
            worker.close()

    thread = threading.Thread(target=_run)
    thread.start()
    try:
        assert entered.wait(5)
        fired = _completed_hooks(captured_hooks)
        assert len(fired) == 1
        kw = fired[0][1]
        assert kw["task_id"] == tid
        assert kw["summary"] == "shipped"
        assert kw["assignee"] == "worker"
        assert kw["run_id"] is not None
        assert "profile_name" in kw
        assert "board" in kw
        assert seen == [("done", "free")]
        assert abandon_kanban_complete(
            "kanban_complete", {"task_id": tid, "summary": "not-the-handoff"},
        ) is False
        assert len(_completed_hooks(captured_hooks)) == 1
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert outcome["ok"] is True


def test_completed_hook_fires_when_cleanup_raises(kanban_home, captured_hooks, monkeypatch):
    def _boom(_conn, _task_id):
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(kb, "_cleanup_workspace", _boom)
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="t", assignee="worker")
        kb.claim_task(conn, tid)
        with pytest.raises(RuntimeError, match="cleanup failed"):
            kb.complete_task(conn, tid, summary="shipped")
        assert kb.get_task(conn, tid).status == "done"
    finally:
        conn.close()
    fired = _completed_hooks(captured_hooks)
    assert len(fired) == 1
    assert fired[0][1]["summary"] == "shipped"
    assert fired[0][1]["task_id"] == tid


def test_abandon_after_done_fires_completed_hook_once(kanban_home, captured_hooks, monkeypatch):
    """A card committed done without the hook still gets exactly one delivery.

    The stored run summary is the payload, not the raw tool arguments.
    """
    from hermes_cli.kanban_db_workspace import abandon_kanban_complete

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="t", assignee="worker")
        kb.claim_task(conn, tid)
        assert kb.complete_task(conn, tid, summary="from-db", fire_lifecycle_hook=False) is True
        assert kb.get_task(conn, tid).status == "done"
    finally:
        conn.close()
    assert _completed_hooks(captured_hooks) == []
    assert abandon_kanban_complete("kanban_block", {"task_id": tid}) is False
    assert abandon_kanban_complete(
        "kanban_complete", {"task_id": tid, "summary": "from-args"},
    ) is True
    fired = _completed_hooks(captured_hooks)
    assert len(fired) == 1
    assert fired[0][1]["summary"] == "from-db"
    assert fired[0][1]["task_id"] == tid
    assert fired[0][1]["assignee"] == "worker"
    assert fired[0][1]["run_id"] is not None
    assert abandon_kanban_complete("kanban_complete", {"task_id": tid}) is False
    assert len(_completed_hooks(captured_hooks)) == 1

    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)
    assert abandon_kanban_complete("kanban_complete", {}) is False


def test_abandon_does_not_fire_when_task_is_not_done(kanban_home, captured_hooks):
    from hermes_cli.kanban_db_workspace import abandon_kanban_complete

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="t", assignee="worker")
    finally:
        conn.close()
    assert abandon_kanban_complete("kanban_complete", {"task_id": tid, "summary": "nope"}) is False
    assert _completed_hooks(captured_hooks) == []


def test_sequential_timeout_after_done_fires_completed_hook(kanban_home, captured_hooks, monkeypatch):
    """The sequential tool runner fires the hook when it gives up on kanban_complete."""
    from agent import tool_executor

    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="t", assignee="worker")
        kb.claim_task(conn, tid)
        assert kb.complete_task(conn, tid, summary="from-db", fire_lifecycle_hook=False) is True
    finally:
        conn.close()

    release = threading.Event()

    def _hang(_agent, **_kwargs):
        release.wait(5)
        return tool_executor._ManagedToolResult(
            result="late", args={}, middleware_trace=[], blocked=False, dispatched=True,
        )

    monkeypatch.setattr(tool_executor, "_run_agent_tool_execution_middleware", _hang)
    monkeypatch.setattr(tool_executor, "_resolve_sequential_tool_timeout", lambda: 2.0)
    monkeypatch.setattr(tool_executor, "_SEQUENTIAL_INTERRUPT_POLL_SECONDS", 0.05)
    monkeypatch.setattr(tool_executor, "_emit_terminal_post_tool_call", lambda *_a, **_k: None)

    class _FakeAgent:
        def __init__(self):
            self._tool_worker_threads = set()
            self._tool_worker_threads_lock = threading.Lock()
            self._interrupt_requested = False

        def _touch_activity(self, _msg):
            return None

    try:
        managed = tool_executor._run_sequential_tool_execution_middleware(
            _FakeAgent(),
            function_name="kanban_complete",
            function_args={"task_id": tid, "summary": "from-args"},
            effective_task_id="t",
            tool_call_id="call_1",
            execute=lambda _args: "unused",
        )
    finally:
        release.set()
    assert isinstance(managed.result, tool_executor._ToolTimeoutResult)
    fired = _completed_hooks(captured_hooks)
    assert len(fired) == 1
    assert fired[0][1]["summary"] == "from-db"
    assert fired[0][1]["task_id"] == tid
