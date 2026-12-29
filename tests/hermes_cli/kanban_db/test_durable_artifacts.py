"""Durable artifact validation when a kanban task completes (#53699)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_workspace as kbw


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.mark.parametrize("scratch_first", [False, True])
def test_complete_task_rejects_missing_durable_artifact(kanban_home, tmp_path, scratch_first):
    """Completion referencing a nonexistent durable artifact is rejected.

    Regression for #53699: a declared artifact outside the scratch
    workspace was handed off by path alone, so a path that never existed
    was accepted and the task silently completed.
    """
    workspace = tmp_path / "persistent"
    workspace.mkdir()
    with kbc.connect() as conn:
        t = kb.create_task(
            conn, title="review doc",
            workspace_kind="scratch" if scratch_first else "dir",
            workspace_path=None if scratch_first else str(workspace),
        )
        artifacts = [str(workspace / "missing.md")]
        if scratch_first:
            task = kb.get_task(conn, t)
            assert task is not None
            scratch = kbw.resolve_workspace(task)
            kbw.set_workspace_path(conn, t, scratch)
            existing = scratch / "report.md"
            existing.write_text("finished\n", encoding="utf-8")
            artifacts.insert(0, str(existing))
        with pytest.raises(kb.ArtifactPreservationError):
            kb.complete_task(
                conn,
                t,
                result="done",
                metadata={"artifacts": artifacts},
            )
        task = kb.get_task(conn, t)
        assert not any(event.kind == "completed" for event in kb.list_events(conn, t))
        assert kb.list_attachments(conn, t) == []
        if scratch_first:
            assert existing.read_text(encoding="utf-8") == "finished\n"
            attachments = kb.task_attachments_dir(t)
            assert not attachments.exists() or not any(attachments.iterdir())
    assert task is not None
    assert task.status == "ready", "task must stay open when the artifact is rejected"


@pytest.mark.parametrize("content", [None, "", "finished\n"])
def test_scratch_task_in_a_custom_folder_validates_its_artifacts(kanban_home, tmp_path, content):
    """A scratch task may run in a folder Hermes does not manage. Nothing is
    copied or cleaned up there, so the declared file itself must be usable."""
    workspace = tmp_path / "own-folder"
    workspace.mkdir()
    deliverable = workspace / "report.md"
    if content is not None:
        deliverable.write_text(content, encoding="utf-8")
    metadata = {"artifacts": [str(deliverable)]}
    with kbc.connect() as conn:
        t = kb.create_task(
            conn, title="write report", workspace_kind="scratch",
            workspace_path=str(workspace),
        )
        if content:
            assert kb.complete_task(conn, t, result="done", metadata=metadata)
            assert deliverable.read_text(encoding="utf-8") == content
        else:
            with pytest.raises(kb.ArtifactPreservationError, match="empty" if content == "" else "does not exist"):
                kb.complete_task(conn, t, result="done", metadata=metadata)
        task = kb.get_task(conn, t)
        assert kb.list_attachments(conn, t) == []
    assert task is not None
    assert task.status == ("done" if content else "ready")


def test_complete_task_rejects_empty_and_directory_durable_artifacts(kanban_home, tmp_path, monkeypatch):
    """Durable artifacts must be non-empty, readable regular files."""
    workspace = tmp_path / "persistent"
    workspace.mkdir()
    empty_file = workspace / "empty.txt"
    empty_file.write_bytes(b"")
    subdir = workspace / "subdir"
    subdir.mkdir()
    with kbc.connect() as conn:
        t = kb.create_task(
            conn, title="collect outputs", workspace_kind="dir",
            workspace_path=str(workspace),
        )
        with pytest.raises(kb.ArtifactPreservationError, match="empty"):
            kb.complete_task(
                conn, t, result="done",
                metadata={"artifacts": [str(empty_file)]},
            )
        with pytest.raises(kb.ArtifactPreservationError, match="regular file"):
            kb.complete_task(
                conn, t, result="done",
                metadata={"artifacts": [str(subdir)]},
            )
        unreadable_file = workspace / "unreadable.txt"
        unreadable_file.write_text("finished\n", encoding="utf-8")
        monkeypatch.setattr(os, "access", lambda path, mode: False)
        with pytest.raises(kb.ArtifactPreservationError, match="not readable"):
            kb.complete_task(
                conn, t, result="done",
                metadata={"artifacts": [str(unreadable_file)]},
            )
        task = kb.get_task(conn, t)
        assert task is not None
        assert task.status == "ready"
        assert not any(event.kind == "completed" for event in kb.list_events(conn, t))


@pytest.mark.parametrize("home_relative", [False, True])
def test_complete_task_accepts_existing_durable_artifact(kanban_home, tmp_path, monkeypatch, home_relative):
    """An existing readable durable artifact is carried through completion."""
    workspace = tmp_path / "persistent"
    workspace.mkdir()
    deliverable = workspace / "report.md"
    deliverable.write_text("finished\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    declared = "~/persistent/report.md" if home_relative else str(deliverable)
    with kbc.connect() as conn:
        t = kb.create_task(
            conn, title="write report", workspace_kind="dir",
            workspace_path=str(workspace),
        )
        assert kb.complete_task(
            conn, t, result="done",
            metadata={"artifacts": [declared]},
        )
        completed = [e for e in kb.list_events(conn, t) if e.kind == "completed"][-1]
        assert completed is not None
        payload = completed.payload
        assert payload is not None
        assert payload["artifacts"] == [declared]
        task = kb.get_task(conn, t)
    assert task is not None
    assert task.status == "done"
