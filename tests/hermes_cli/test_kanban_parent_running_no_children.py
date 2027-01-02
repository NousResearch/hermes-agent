"""Regression tests for #172347 — the summary-card (parent) deadlock.

A parent worker creates child cards, unlinks them so the dispatcher can spawn
them, then keeps heartbeating while it polls for their results. The card stays
``running``, holds a ``max_in_progress_per_profile`` slot, and the link graph
is empty — which used to be invisible to ``kanban diagnostics``.

These tests cover:
1. ``task_graph_contexts`` surfaces ``children_unlinked`` (the ``unlinked``
   event lives on the CHILD card and survives the link deletion).
2. ``parent_running_no_children`` fires only for a running, heartbeating card
   with 0 linked children and >= 1 unlinked child.
3. The rule stays quiet for the benign shapes (still linked, terminal card,
   stale heartbeat, no unlinked child).
"""
from __future__ import annotations

import time

import pytest


@pytest.fixture
def kb(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    from hermes_cli import kanban_db

    kanban_db.init_db()
    return kanban_db


def _connect():
    from hermes_cli import kanban_db_connect as kbc

    return kbc.connect()


def _task(**overrides):
    base = {
        "id": "t_parent01",
        "title": "summary card",
        "assignee": "default",
        "status": "running",
        "consecutive_failures": 0,
        "last_failure_error": None,
        "started_at": 100,
        "last_heartbeat_at": None,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# task_graph_contexts: children_unlinked
# ---------------------------------------------------------------------------


def test_graph_context_lists_unlinked_children(kb):
    conn = _connect()
    try:
        parent = kb.create_task(conn, title="parent", assignee="default")
        child = kb.create_task(conn, title="child", parents=[parent], assignee="atlas")
        before = kb.task_graph_context(conn, parent)
        assert [c["id"] for c in before["children"]] == [child]
        assert before["children_unlinked"] == []

        kb.unlink_tasks(conn, parent, child)

        after = kb.task_graph_context(conn, parent)
        assert after["children"] == []
        assert [c["id"] for c in after["children_unlinked"]] == [child]
        assert after["children_unlinked"][0]["status"] == "ready"
    finally:
        conn.close()


def test_graph_context_children_unlinked_empty_for_unrelated_task(kb):
    conn = _connect()
    try:
        parent = kb.create_task(conn, title="parent", assignee="default")
        child = kb.create_task(conn, title="child", parents=[parent], assignee="atlas")
        kb.unlink_tasks(conn, parent, child)
        other = kb.create_task(conn, title="other", assignee="nova")

        ctx = kb.task_graph_context(conn, other)
        assert ctx["children"] == []
        assert ctx["children_unlinked"] == []
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# parent_running_no_children rule
# ---------------------------------------------------------------------------


def _graph(children=(), unlinked=()):
    return {
        "parents": [],
        "children": list(children),
        "children_unlinked": list(unlinked),
    }


def test_parent_running_no_children_fires():
    from hermes_cli import kanban_diagnostics as kd

    now = int(time.time())
    task = _task(last_heartbeat_at=now - 60, started_at=now - 3600)
    graph = _graph(unlinked=[
        {"id": "t_child01", "title": "c1", "status": "done"},
        {"id": "t_child02", "title": "c2", "status": "running"},
    ])
    diags = kd.compute_task_diagnostics(task, [], [], now=now, graph=graph)
    assert [d.kind for d in diags] == ["parent_running_no_children"]
    d = diags[0]
    assert d.severity == "warning"
    assert d.data["children_unlinked"] == ["t_child01", "t_child02"]
    assert d.data["children_open"] == ["t_child02"]
    # Inspection first: a bare ``complete`` on a live claim is refused, so the
    # rule must not recommend it (nor the link that demotes a ready child).
    commands = [a.payload.get("command") or "" for a in d.actions]
    assert commands[0] == "hermes kanban show t_parent01"
    assert "hermes kanban tail t_parent01" in commands
    assert not any(c.startswith("hermes kanban complete") for c in commands)
    assert not any(c.startswith("hermes kanban link") for c in commands)
    assert "may hold" in d.detail and "unlimited by default" in d.detail


def test_parent_running_no_children_silent_when_children_still_linked():
    from hermes_cli import kanban_diagnostics as kd

    now = int(time.time())
    task = _task(last_heartbeat_at=now - 60)
    graph = _graph(
        children=[{"id": "t_child01", "title": "c1", "status": "running"}],
        unlinked=[{"id": "t_child01", "title": "c1", "status": "running"}],
    )
    assert kd.compute_task_diagnostics(task, [], [], now=now, graph=graph) == []


def test_parent_running_no_children_silent_for_stale_heartbeat():
    from hermes_cli import kanban_diagnostics as kd

    now = int(time.time())
    task = _task(last_heartbeat_at=now - 2 * 3600)  # past the stale window
    graph = _graph(unlinked=[{"id": "t_child01", "title": "c1", "status": "todo"}])
    assert kd.compute_task_diagnostics(task, [], [], now=now, graph=graph) == []


def test_parent_running_no_children_silent_without_unlinked_child():
    from hermes_cli import kanban_diagnostics as kd

    now = int(time.time())
    task = _task(last_heartbeat_at=now - 60)
    assert kd.compute_task_diagnostics(task, [], [], now=now, graph=_graph()) == []


def test_parent_running_no_children_silent_when_not_running():
    from hermes_cli import kanban_diagnostics as kd

    now = int(time.time())
    graph = _graph(unlinked=[{"id": "t_child01", "title": "c1", "status": "done"}])
    for status in ("todo", "ready", "blocked", "done", "archived"):
        task = _task(status=status, last_heartbeat_at=now - 60)
        assert kd.compute_task_diagnostics(task, [], [], now=now, graph=graph) == []


def test_parent_running_no_children_silent_without_graph():
    from hermes_cli import kanban_diagnostics as kd

    now = int(time.time())
    task = _task(last_heartbeat_at=now - 60)
    assert kd.compute_task_diagnostics(task, [], [], now=now) == []


def test_parent_running_no_children_does_not_hint_link_or_complete():
    """Re-linking demotes a ready child to todo (link_tasks) and a bare
    ``complete`` on a live claim is refused — neither is a recovery action."""
    from hermes_cli import kanban_diagnostics as kd

    now = int(time.time())
    task = _task(last_heartbeat_at=now - 60)
    graph = _graph(unlinked=[
        {"id": "t_child_busy", "title": "busy", "status": "running"},
        {"id": "t_child_idle", "title": "idle", "status": "ready"},
        {"id": "t_child_done", "title": "done", "status": "done"},
    ])
    diags = kd.compute_task_diagnostics(task, [], [], now=now, graph=graph)
    assert [d.kind for d in diags] == ["parent_running_no_children"]
    commands = [a.payload.get("command") or "" for d in diags for a in d.actions]
    assert not [c for c in commands if c.startswith("hermes kanban link ")]
    assert not [c for c in commands if c.startswith("hermes kanban complete ")]
    assert commands[0] == "hermes kanban show t_parent01"


def test_parent_running_no_children_all_unlinked_children_running():
    from hermes_cli import kanban_diagnostics as kd

    now = int(time.time())
    task = _task(last_heartbeat_at=now - 60)
    graph = _graph(unlinked=[
        {"id": "t_child_busy", "title": "busy", "status": "running"},
    ])
    diags = kd.compute_task_diagnostics(task, [], [], now=now, graph=graph)
    assert [d.kind for d in diags] == ["parent_running_no_children"]
    assert not [a for d in diags for a in d.actions
                if (a.payload.get("command") or "").startswith("hermes kanban link ")]
    assert any(a.payload.get("command") == "hermes kanban show t_parent01"
               for d in diags for a in d.actions)


def test_graph_contexts_handles_more_ids_than_sqlite_expression_limit(kb):
    """A fleet board passes every non-archived id to ``task_graph_contexts``.

    An OR-clause per id builds a SQLite expression tree that raises
    ``OperationalError: Expression tree is too large`` past ~996 ids, which
    would break ``kanban diagnostics`` for every card on a large board.
    """
    conn = _connect()
    try:
        parent = kb.create_task(conn, title="parent", assignee="default")
        child = kb.create_task(conn, title="child", parents=[parent], assignee="atlas")
        kb.unlink_tasks(conn, parent, child)
        ids = [parent, child] + [f"t_filler{i:05d}" for i in range(1200)]

        contexts = kb.task_graph_contexts(conn, ids)

        assert [c["id"] for c in contexts[parent]["children_unlinked"]] == [child]
        assert contexts[child]["children_unlinked"] == []
        assert contexts["t_filler00000"]["children_unlinked"] == []
    finally:
        conn.close()


def test_graph_contexts_scans_unlinked_events_in_pages(kb, monkeypatch):
    """More ``unlinked`` events than one scan page are still all returned."""
    from hermes_cli import kanban_db_graph as kbg

    monkeypatch.setattr(kbg, "_UNLINKED_SCAN_CHUNK", 2)
    conn = _connect()
    try:
        parent = kb.create_task(conn, title="parent", assignee="default")
        children = [kb.create_task(conn, title=f"child{i}", parents=[parent], assignee="atlas")
                    for i in range(5)]
        for c in children:
            kb.unlink_tasks(conn, parent, c)

        ctx = kb.task_graph_context(conn, parent)
        assert sorted(c["id"] for c in ctx["children_unlinked"]) == sorted(children)
    finally:
        conn.close()


def test_link_child_back_while_parent_running_demotes_the_child(kb):
    """``link_tasks`` demotes a ready child to todo while the parent runs.

    Reviewer point: restoring the edge is the wrong general recovery action —
    this test pins the child state the hint would leave behind.
    """
    conn = _connect()
    try:
        parent = kb.create_task(conn, title="parent", assignee="default")
        # Parent is not done, so the child starts in todo; unlinking releases
        # it (recompute_ready) into ready — the state the old link hint named.
        child = kb.create_task(conn, title="child", parents=[parent], assignee="atlas")
        assert kb.get_task(conn, child).status == "todo"
        kb.unlink_tasks(conn, parent, child)
        assert kb.get_task(conn, child).status == "ready"

        kb.link_tasks(conn, parent, child)

        assert kb.get_task(conn, child).status == "todo"
    finally:
        conn.close()
