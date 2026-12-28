"""Tests for kanban lifecycle plugin hooks.

Verifies that claim/complete/block transitions fire the
kanban_task_claimed / kanban_task_completed / kanban_task_blocked plugin
hooks AFTER the board DB change is committed, with the documented kwargs,
and that a misbehaving hook callback never breaks the transition.
"""

from __future__ import annotations

import sqlite3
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
    for hook in ("kanban_task_claimed", "kanban_task_completed", "kanban_task_blocked",
                 "on_kanban_task_created"):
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


def _created_events(events):
    return [kw for name, kw in events if name == "on_kanban_task_created"]


def test_task_created_hook_fires_once_with_documented_kwargs(kanban_home, captured_hooks):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="secret title", body="secret body", assignee="Worker")
    finally:
        conn.close()
    fired = _created_events(captured_hooks)
    assert len(fired) == 1
    kw = fired[0]
    # telemetry_schema_version is injected by invoke_hook for every hook.
    assert {"task_id", "board", "assignee", "run_id", "profile_name"} <= set(kw)
    assert "title" not in kw and "body" not in kw and "status" not in kw
    assert kw["task_id"] == tid
    assert kw["board"] == "default"
    assert kw["assignee"] == "worker"
    assert kw["run_id"] is None
    assert "profile_name" in kw
    assert "secret title" not in kw.values()
    assert "secret body" not in kw.values()


def test_task_created_hook_sees_committed_row(kanban_home):
    """The callback runs after commit, lock free: a second connection sees the row."""
    db_path = kb.kanban_db_path()
    seen = []

    def _probe(task_id=None, **_kw):
        other = sqlite3.connect(str(db_path), timeout=0, isolation_level=None)
        try:
            row = other.execute("SELECT title FROM tasks WHERE id = ?", (task_id,)).fetchone()
            try:
                other.execute("BEGIN IMMEDIATE")
                other.execute("ROLLBACK")
                lock = "free"
            except sqlite3.OperationalError as exc:
                lock = str(exc)
            seen.append((row[0] if row else None, lock))
        finally:
            other.close()

    mgr = get_plugin_manager()
    saved = {k: list(v) for k, v in mgr._hooks.items()}
    mgr._hooks.setdefault("on_kanban_task_created", []).append(_probe)
    try:
        conn = kbc.connect()
        try:
            tid = kb.create_task(conn, title="visible", assignee="worker")
        finally:
            conn.close()
    finally:
        mgr._hooks = saved
    assert seen == [("visible", "free")]


def test_misbehaving_task_created_hook_does_not_break_creation(kanban_home):
    mgr = get_plugin_manager()
    saved = {k: list(v) for k, v in mgr._hooks.items()}

    def _boom(**kw):
        raise RuntimeError("plugin exploded")

    mgr._hooks.setdefault("on_kanban_task_created", []).append(_boom)
    try:
        conn = kbc.connect()
        try:
            tid = kb.create_task(conn, title="kept", assignee="worker")
            assert tid
            assert kb.get_task(conn, tid) is not None
        finally:
            conn.close()
    finally:
        mgr._hooks = saved


def test_task_created_hook_skips_idempotency_hit(kanban_home, captured_hooks):
    conn = kbc.connect()
    try:
        first = kb.create_task(conn, title="one", assignee="worker", idempotency_key="k-1")
        second = kb.create_task(conn, title="dup", assignee="worker", idempotency_key="k-1")
    finally:
        conn.close()
    assert first == second
    assert [kw["task_id"] for kw in _created_events(captured_hooks)] == [first]


def test_task_created_hook_fires_for_decomposed_children(kanban_home, captured_hooks):
    from hermes_cli.kanban_db_graph import decompose_triage_task

    conn = kbc.connect()
    try:
        root = kb.create_task(conn, title="root", triage=True)
        captured_hooks.clear()
        child_ids = decompose_triage_task(
            conn, root, root_assignee="orch",
            children=[{"title": "a", "assignee": "researcher"}, {"title": "b"}],
        )
    finally:
        conn.close()
    assert child_ids
    fired = _created_events(captured_hooks)
    assert [kw["task_id"] for kw in fired] == list(child_ids)
    assert fired[0]["assignee"] == "researcher"
    assert fired[1]["assignee"] is None


def test_task_created_hook_fires_for_swarm_tasks(kanban_home, captured_hooks):
    from hermes_cli.kanban_swarm import SwarmWorkerSpec, create_swarm

    conn = kbc.connect()
    try:
        created = create_swarm(
            conn,
            goal="Ship it.",
            workers=[
                SwarmWorkerSpec(profile="Researcher-A", title="Scan A", body="A"),
                SwarmWorkerSpec(profile="Researcher-B", title="Scan B", body="B"),
            ],
            verifier_assignee="Reviewer",
            synthesizer_assignee="Writer",
            created_by="Swarm-Orchestrator",
            idempotency_key="swarm-1",
        )
        expected = [created.root_id, *created.worker_ids, created.verifier_id, created.synthesizer_id]
        fired = _created_events(captured_hooks)
        assert [kw["task_id"] for kw in fired] == expected
        assert [kw["assignee"] for kw in fired] == [
            "swarm-orchestrator", "researcher-a", "researcher-b", "reviewer", "writer",
        ]
        assert [
            (kb.get_task(conn, kw["task_id"]) or {}).assignee for kw in fired
        ] == [kw["assignee"] for kw in fired]

        captured_hooks.clear()
        again = create_swarm(
            conn,
            goal="Ship it.",
            workers=[SwarmWorkerSpec(profile="researcher-a", title="Scan A", body="A")],
            verifier_assignee="reviewer",
            synthesizer_assignee="writer",
            idempotency_key="swarm-1",
        )
        assert again.root_id == created.root_id
        assert _created_events(captured_hooks) == []
    finally:
        conn.close()


def test_task_created_hook_skips_reused_plain_root_in_swarm(kanban_home, captured_hooks):
    """A plain task reused as swarm root via idempotency_key (no topology to
    recover) must not fire on_kanban_task_created; the new graph members do."""
    from hermes_cli.kanban_swarm import SwarmWorkerSpec, create_swarm

    conn = kbc.connect()
    try:
        root = kb.create_task(conn, title="plain", assignee="someone", idempotency_key="swarm-k")
        captured_hooks.clear()
        created = create_swarm(
            conn,
            goal="Ship it.",
            workers=[SwarmWorkerSpec(profile="researcher", title="Scan", body="A")],
            verifier_assignee="reviewer",
            synthesizer_assignee="writer",
            idempotency_key="swarm-k",
        )
    finally:
        conn.close()
    assert created.root_id == root
    fired_ids = [kw["task_id"] for kw in _created_events(captured_hooks)]
    assert root not in fired_ids
    assert fired_ids == [*created.worker_ids, created.verifier_id, created.synthesizer_id]


def test_task_created_hook_uses_explicit_board(kanban_home, captured_hooks):
    from hermes_cli.kanban_db_boards import create_board

    create_board("alpha")
    conn = kbc.connect(board="alpha")
    try:
        tid = kb.create_task(conn, title="boarded", assignee="worker", board="ALPHA")
    finally:
        conn.close()
    fired = _created_events(captured_hooks)
    assert len(fired) == 1
    assert fired[0]["task_id"] == tid
    assert fired[0]["board"] == "alpha"
