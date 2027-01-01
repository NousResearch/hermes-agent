"""Declared kanban result files given as relative paths belong to the task's workspace (#176336)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.kanban_watchers_notifier import _fmt_completed
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_workspace as kbw
from tools import kanban_tools
from tools.terminal_tool import record_session_cwd


@pytest.fixture
def conn(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    # The completing process (gateway, CLI) runs elsewhere, next to a file of the same name.
    cwd = tmp_path / "elsewhere"
    (cwd / "out").mkdir(parents=True)
    (cwd / "out" / "report.md").write_text("decoy", encoding="utf-8")
    monkeypatch.chdir(cwd)
    with kbc.connect_closing() as c:
        yield c


def _task(conn, tmp_path, kind):
    where = {"workspace_path": str(tmp_path / "proj")} if kind == "dir" else {}
    task_id = kb.create_task(conn, title="report", workspace_kind=kind, **where)
    workspace = kbw.resolve_workspace(kb.get_task(conn, task_id))
    kbw.set_workspace_path(conn, task_id, workspace)
    (workspace / "out").mkdir(parents=True)
    (workspace / "out" / "report.md").write_text("real", encoding="utf-8")
    return task_id, workspace


@pytest.mark.parametrize("kind", ["scratch", "dir"])
def test_relative_artifacts_resolve_in_the_task_workspace(conn, tmp_path, kind):
    """The workspace's file is handed on once, not the one under the process cwd, and an entry that
    leaves the workspace is refused and named."""
    task_id, workspace = _task(conn, tmp_path, kind)
    (workspace.parent / "outside.txt").write_text("private", encoding="utf-8")
    (workspace / "link.txt").symlink_to(workspace.parent / "outside.txt")
    refused = ["../outside.txt", "link.txt"]

    assert kb.complete_task(
        conn, task_id, summary=f"wrote {workspace}/out/report.md",
        metadata={"artifacts": ["out/report.md", "./out/report.md", *refused]},
    )
    payload = [e for e in kb.list_events(conn, task_id) if e.kind == "completed"][-1].payload
    delivered, *rest = payload["artifacts"]
    assert Path(delivered).is_absolute() and Path(delivered).read_text(encoding="utf-8") == "real"
    assert rest == payload["missing_artifacts"] == refused


@pytest.mark.parametrize("handler", ["_handle_complete", "_handle_request_review"])
def test_relative_artifact_follows_the_worker_into_a_subfolder(conn, tmp_path, monkeypatch, handler):
    """Worker's terminal is in ``out``: a name that also exists at the workspace root as another file is
    refused with both paths before anything is deleted; one that exists only in ``out`` is delivered."""
    task_id, workspace = _task(conn, tmp_path, "scratch")
    kb.claim_task(conn, task_id)
    (workspace / "report.md").write_text("old", encoding="utf-8")
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(kb.get_task(conn, task_id).current_run_id))
    record_session_cwd("worker-session", str(workspace / "out"))

    def finish():
        return getattr(kanban_tools, handler)({"summary": "done", "artifacts": ["report.md"]}, task_id="worker-session")

    refusal = finish()
    assert str(workspace / "report.md") in refusal and str(workspace / "out" / "report.md") in refusal
    assert kb.get_task(conn, task_id).status == "running" and workspace.exists()

    (workspace / "report.md").unlink()
    assert '"ok": true' in finish()
    payload = [e for e in kb.list_events(conn, task_id) if e.kind in ("completed", "review_requested")][-1].payload
    assert [Path(p).read_text(encoding="utf-8") for p in payload["artifacts"]] == ["real"]


def test_missing_relative_artifact_is_reported(conn, tmp_path):
    """Scratch: the handoff is refused while the workspace still exists. Kept workspace: the
    completion message names the file."""
    task_id, workspace = _task(conn, tmp_path, "scratch")
    with pytest.raises(kb.ArtifactPreservationError, match="nope.md"):
        kb.complete_task(conn, task_id, summary="done", metadata={"artifacts": ["out/nope.md"]})
    assert workspace.exists() and kb.get_task(conn, task_id).status != "done"

    task_id, workspace = _task(conn, tmp_path, "dir")
    assert kb.complete_task(conn, task_id, summary="done", metadata={"artifacts": ["out/nope.md"]})
    event = [e for e in kb.list_events(conn, task_id) if e.kind == "completed"][-1]
    message = _fmt_completed(event, SimpleNamespace(head="card", title="report", task=None))[0]
    assert str(workspace / "out" / "nope.md") in message
