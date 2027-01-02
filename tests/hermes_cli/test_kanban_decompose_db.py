"""Tests for decompose_triage_task — the DB-layer atomic fan-out
from the triage column. LLM-free by design.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_graph import decompose_triage_task
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _create_triage(conn, title="rough idea", body=None, assignee=None, tenant=None):
    return kb.create_task(
        conn,
        title=title,
        body=body,
        assignee=assignee,
        tenant=tenant,
        triage=True,
    )


def test_decompose_records_audit_comment_and_event(kanban_home):
    with kbc.connect() as conn:
        tid = _create_triage(conn)
        child_ids = decompose_triage_task(
            conn,
            tid,
            root_assignee="orch",
            children=[{"title": "task A", "assignee": "researcher"}],
            author="alice",
        )
    assert child_ids is not None

    with kbc.connect() as conn:
        comments = kb.list_comments(conn, tid)
        events = kb.list_events(conn, tid)

    assert comments
    assert any(ev.kind == "decomposed" for ev in events)


def test_decomposed_child_inherits_root_project_id(kanban_home):
    """Auto-decomposed children must not land with ``project_id IS NULL``.

    A NULL project drops the child out of every project-scoped view
    (dashboard grouping, per-project WIP caps, admission gates), so the
    fan-out inherits the root's project. There is no per-child
    ``project_id`` override: ``_insert_decomposed_child`` reads it from
    ``root_row`` unconditionally.
    """
    with kbc.connect() as conn:
        tid = _create_triage(conn)
        conn.execute("UPDATE tasks SET project_id = 'p_inherit' WHERE id = ?", (tid,))
        child_ids = decompose_triage_task(
            conn, tid, root_assignee=None,
            children=[{"title": "child A"}, {"title": "child B"}],
            author="alice",
        )
    assert child_ids and len(child_ids) == 2

    with kbc.connect() as conn:
        got = {
            cid: conn.execute(
                "SELECT project_id FROM tasks WHERE id = ?", (cid,),
            ).fetchone()[0]
            for cid in child_ids
        }
    assert got == {child_ids[0]: "p_inherit", child_ids[1]: "p_inherit"}


def test_decomposed_child_project_stays_null_without_root_project(kanban_home):
    """No fabricated project: a project-less root still yields project-less kids."""
    with kbc.connect() as conn:
        tid = _create_triage(conn)
        child_ids = decompose_triage_task(
            conn, tid, root_assignee=None,
            children=[{"title": "child A"}],
            author="alice",
        )
    assert child_ids
    with kbc.connect() as conn:
        got = conn.execute(
            "SELECT project_id FROM tasks WHERE id = ?", (child_ids[0],),
        ).fetchone()[0]
    assert got is None
