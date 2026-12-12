"""Hard-delete audit trail + dashboard archive-first guard (t_d7366009).

Fleet governance depends on deletions being attributable: every hard delete
must leave exactly one durable row in ``task_deletions`` — a table ``gc_events``
and ``_delete_task_relations`` never touch — naming the deleted id, title,
actor, and via=cli|dashboard. The dashboard's DELETE route must enforce the
same archive-first guard the CLI applies (archive, then ``archive --rm``).
"""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

from hermes_cli import kanban as kcli
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _deletion_rows(conn, task_id: str) -> list:
    return conn.execute(
        "SELECT * FROM task_deletions WHERE task_id = ? ORDER BY id", (task_id,)
    ).fetchall()


# --- DB layer ---------------------------------------------------------------


def test_delete_archived_task_leaves_one_audit_row_naming_the_actor(kanban_home):
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="burn me", assignee="ops")
        assert kb.archive_task(conn, tid)
        assert kb.delete_archived_task(conn, tid, actor="levi", via="cli") is True

        rows = _deletion_rows(conn, tid)
        assert len(rows) == 1, "hard delete must leave exactly one audit line"
        row = rows[0]
        assert row["task_id"] == tid
        assert row["title"] == "burn me"
        assert row["status"] == "archived"
        assert row["assignee"] == "ops"
        assert row["actor"] == "levi"
        assert row["via"] == "cli"
        assert row["created_at"] > 0
        # The task itself and its relations are gone; only the audit row remains.
        assert kb.get_task(conn, tid) is None
        assert conn.execute("SELECT COUNT(*) FROM task_events WHERE task_id = ?", (tid,)).fetchone()[0] == 0


def test_delete_archived_task_refuses_unarchived_without_audit_row(kanban_home):
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="keep me")
        assert kb.delete_archived_task(conn, tid, actor="levi", via="cli") is False
        assert _deletion_rows(conn, tid) == []
        assert kb.get_task(conn, tid) is not None


def test_delete_task_leaves_audit_row_with_explicit_via(kanban_home):
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="direct purge", assignee="ops")
        assert kb.delete_task(conn, tid, actor="ops", via="db") is True
        rows = _deletion_rows(conn, tid)
        assert len(rows) == 1
        assert rows[0]["actor"] == "ops"
        assert rows[0]["via"] == "db"
        assert kb.get_task(conn, tid) is None


def test_delete_task_unknown_id_writes_no_audit_row(kanban_home):
    with kbc.connect_closing() as conn:
        assert kb.delete_task(conn, "t_deadbeef", actor="ops", via="db") is False
        assert conn.execute("SELECT COUNT(*) FROM task_deletions").fetchone()[0] == 0


def test_deletion_audit_survives_gc_events(kanban_home):
    """gc_events prunes task_events for terminal tasks; it must never touch
    the deletion audit (that row is the only evidence a purged card existed)."""
    with kbc.connect_closing() as conn:
        keep = kb.create_task(conn, title="witness", assignee="ops")
        kb.add_comment(conn, keep, "worker", "deliverable: none")  # parity scaffold ships nothing
        assert kb.complete_task(conn, keep, result="done")
        tid = kb.create_task(conn, title="burn me")
        assert kb.archive_task(conn, tid)
        assert kb.delete_archived_task(conn, tid, actor="levi", via="cli")
        kb.gc_events(conn, older_than_seconds=0)
        assert len(_deletion_rows(conn, tid)) == 1


# --- CLI layer --------------------------------------------------------------


def test_cli_archive_rm_records_profile_actor(kanban_home, monkeypatch):
    monkeypatch.setattr("hermes_cli.profiles.current_profile_name", lambda _scope: "levi")
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="cli purge", assignee="ops")
        assert kb.archive_task(conn, tid)
    rc = kcli._cmd_archive(Namespace(task_ids=[], purge_ids=[tid]))
    assert rc == 0
    with kbc.connect_closing() as conn:
        rows = _deletion_rows(conn, tid)
        assert len(rows) == 1
        assert rows[0]["actor"] == "levi"
        assert rows[0]["via"] == "cli"


def test_cli_deletions_lists_audit_lines(kanban_home, capsys):
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="listed purge")
        assert kb.archive_task(conn, tid)
        assert kb.delete_archived_task(conn, tid, actor="levi", via="cli")
    capsys.readouterr()
    rc = kcli._cmd_deletions(Namespace(limit=50, json=True))
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 1
    assert payload[0]["task_id"] == tid
    assert payload[0]["actor"] == "levi"
    assert payload[0]["via"] == "cli"
    rc = kcli._cmd_deletions(Namespace(limit=50, json=False))
    assert rc == 0
    text = capsys.readouterr().out
    assert tid in text and "levi" in text and "cli" in text


# --- Dashboard route --------------------------------------------------------


def _dashboard_client():
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import importlib.util

    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location(
        "hermes_dashboard_plugin_kanban_delete_audit_test", plugin_file,
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    app = fastapi.FastAPI()
    app.include_router(mod.router, prefix="/api/plugins/kanban")
    return TestClient(app)


def test_dashboard_delete_refuses_unarchived_task(kanban_home):
    client = _dashboard_client()
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="live card", assignee="ops")
    r = client.delete(f"/api/plugins/kanban/tasks/{tid}")
    assert r.status_code == 409
    assert "archiv" in r.json()["detail"].lower()
    with kbc.connect_closing() as conn:
        assert kb.get_task(conn, tid) is not None
        assert _deletion_rows(conn, tid) == []


def test_dashboard_delete_archived_task_records_audit_line(kanban_home):
    client = _dashboard_client()
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="archived card", assignee="ops")
        assert kb.archive_task(conn, tid)
    r = client.delete(f"/api/plugins/kanban/tasks/{tid}")
    assert r.status_code == 200
    assert r.json() == {"deleted": True, "task_id": tid}
    with kbc.connect_closing() as conn:
        assert kb.get_task(conn, tid) is None
        rows = _deletion_rows(conn, tid)
        assert len(rows) == 1
        assert rows[0]["via"] == "dashboard"
        assert rows[0]["actor"] == "dashboard"


def test_dashboard_delete_actor_override_is_recorded(kanban_home):
    client = _dashboard_client()
    with kbc.connect_closing() as conn:
        tid = kb.create_task(conn, title="named purge")
        assert kb.archive_task(conn, tid)
    r = client.delete(f"/api/plugins/kanban/tasks/{tid}?actor=marisa")
    assert r.status_code == 200
    with kbc.connect_closing() as conn:
        rows = _deletion_rows(conn, tid)
        assert len(rows) == 1
        assert rows[0]["actor"] == "marisa"
        assert rows[0]["via"] == "dashboard"


def test_dashboard_delete_unknown_task_is_404(kanban_home):
    client = _dashboard_client()
    r = client.delete("/api/plugins/kanban/tasks/t_nosuch00")
    assert r.status_code == 404
