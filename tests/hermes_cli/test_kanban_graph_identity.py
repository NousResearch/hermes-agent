"""Graph identity is completion history, not prerequisite edges."""
import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_graph import decompose_triage_task
from hermes_cli import kanban_db_connect as kbc


def test_completed_decomposition_survives_retriage(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    with kbc.connect_closing() as conn:
        prerequisite = kb.create_task(conn, title="prerequisite", tenant="business-a")
        root = kb.create_task(conn, title="root", triage=True, tenant="business-a", parents=[prerequisite])
        downstream = kb.create_task(conn, title="downstream", parents=[root], tenant="business-a")
        specs = [{"title": "work", "assignee": "default"}]
        first = decompose_triage_task(conn, root, root_assignee="default", children=specs)
        assert first and kb.get_task(conn, first[0]).tenant == "business-a"
        assert conn.execute("SELECT 1 FROM task_links WHERE parent_id=? AND child_id=?", (prerequisite, root)).fetchone()
        assert conn.execute("SELECT 1 FROM task_links WHERE parent_id=? AND child_id=?", (root, downstream)).fetchone()
        # Retention must not erase the identity of a completed fan-out.
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='done' WHERE id=?", (root,))
            conn.execute("UPDATE task_events SET created_at=0 WHERE task_id=?", (root,))
        assert kb.gc_events(conn, older_than_seconds=1) > 0
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='triage' WHERE id=?", (root,))
        before = list(conn.execute("SELECT id FROM tasks ORDER BY id"))
        assert decompose_triage_task(conn, root, root_assignee="default", children=specs) is None
        assert list(conn.execute("SELECT id FROM tasks ORDER BY id")) == before
        assert conn.execute("SELECT count(*) FROM task_events WHERE task_id=? AND kind='decomposed'", (root,)).fetchone()[0] == 1
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_parent_tenant_is_inherited_at_creation_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.delenv("HERMES_TENANT", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    from tools.kanban_tools import _handle_create
    with kbc.connect_closing() as conn:
        unscoped = kb.create_task(conn, title="unscoped")
        parent = kb.create_task(conn, title="parent", tenant="business-a")
        for explicit, expected in [(None, "business-a"), ("business-b", "business-b")]:
            child = kb.create_task(conn, title="child", parents=[unscoped, parent], tenant=explicit)
            assert kb.get_task(conn, child).tenant == expected
        result = json.loads(_handle_create({"title": "tool child", "assignee": "default", "parents": [parent]}))
        assert result["ok"]
        assert kb.get_task(conn, result["task_id"]).tenant == "business-a"
        with pytest.raises(ValueError, match="unknown parent"):
            kb.create_task(conn, title="invalid", parents=["missing"])
        assert kb.get_task(conn, unscoped).tenant is None


@pytest.fixture
def link_board(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    path = kb.kanban_db_path().resolve()
    assert path.is_relative_to(tmp_path.resolve())
    with kbc.connect_closing(path) as conn:
        yield conn


def test_link_refusal_shows_dependency_cycle(link_board):
    conn = link_board
    start = kb.create_task(conn, title="start")
    left = kb.create_task(conn, title="left", parents=[start])
    right = kb.create_task(conn, title="right", parents=[start])
    end = kb.create_task(conn, title="end", parents=[left, right])

    def snapshot():
        return {table: list(conn.execute(f"SELECT * FROM {table} ORDER BY rowid"))
                for table in ("tasks", "task_links", "task_events")}

    before = snapshot()
    with pytest.raises(ValueError, match="would create a cycle") as exc:
        kb.link_tasks(conn, end, start)
    assert str(exc.value).endswith(f"{end} -> {start} -> {min(left, right)} -> {end}")
    assert snapshot() == before
    assert kb.link_tasks(conn, end, kb.create_task(conn, title="next"))


def test_long_cycle_reports_both_ends_and_omitted_count(link_board):
    conn = link_board
    chain = []
    for index in range(20):
        chain.append(kb.create_task(conn, title=str(index), parents=chain[-1:]))
    with pytest.raises(ValueError, match="would create a cycle") as exc:
        kb.link_tasks(conn, chain[-1], chain[0])
    cycle = [chain[-1], *chain]
    shown = [*cycle[:6], "... (9 omitted) ...", *cycle[-6:]]
    assert str(exc.value).endswith(" -> ".join(shown))
