"""A dir/worktree task with nothing to anchor its workspace is refused at create
time (#159047), instead of failing spawn on every attempt and giving up."""

from __future__ import annotations

import os

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import projects_db as pdb


@pytest.fixture
def kanban_conn(tmp_path):
    c = kbc.connect(db_path=tmp_path / "kanban.db")
    try:
        yield c
    finally:
        c.close()


def _count(conn):
    return conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]


@pytest.mark.parametrize("kind", ["worktree", "dir"])
def test_pathless_persistent_workspace_is_refused(kanban_conn, kind):
    with pytest.raises(ValueError) as exc:
        kb.create_task(kanban_conn, title="pathless", workspace_kind=kind)
    msg = str(exc.value)
    assert "needs a workspace" in msg
    assert "default_workdir" in msg and "scratch" in msg
    assert _count(kanban_conn) == 0


def test_unknown_project_is_named_with_known_slugs(kanban_conn):
    with pdb.connect_closing() as pc:
        pdb.create_project(pc, name="Ops Dashboard", folders=["/tmp/ops"], slug="ops-dashboard")
    with pytest.raises(ValueError) as exc:
        kb.create_task(kanban_conn, title="typo", workspace_kind="worktree",
                       project_id="ops-dash")
    msg = str(exc.value)
    assert "'ops-dash' did not match" in msg
    assert "ops-dashboard" in msg
    assert _count(kanban_conn) == 0


def test_project_without_primary_folder_is_named(kanban_conn):
    with pdb.connect_closing() as pc:
        pid = pdb.create_project(pc, name="Empty", folders=[])
        slug = pdb.get_project(pc, pid).slug
    with pytest.raises(ValueError) as exc:
        kb.create_task(kanban_conn, title="x", workspace_kind="worktree", project_id=slug)
    assert "has no primary folder" in str(exc.value)


def test_explicit_path_still_accepted(kanban_conn, tmp_path):
    tid = kb.create_task(kanban_conn, title="dir", workspace_kind="dir",
                         workspace_path=str(tmp_path))
    assert kb.get_task(kanban_conn, tid).workspace_path == str(tmp_path)


def test_project_repo_still_accepted(kanban_conn):
    with pdb.connect_closing() as pc:
        pid = pdb.create_project(pc, name="Web", folders=["/tmp/web"])
        proj = pdb.get_project(pc, pid)
    tid = kb.create_task(kanban_conn, title="x", workspace_kind="worktree", project_id=proj.slug)
    assert kb.get_task(kanban_conn, tid).workspace_path == os.path.join(
        proj.primary_path, ".worktrees", tid)


def test_board_default_workdir_still_accepted(kanban_conn, tmp_path, monkeypatch):
    monkeypatch.setattr(kb, "_board_meta_for", lambda board: {"default_workdir": str(tmp_path)})
    tid = kb.create_task(kanban_conn, title="x", workspace_kind="worktree")
    assert kb.get_task(kanban_conn, tid).workspace_path == str(tmp_path)


def test_scratch_is_unaffected(kanban_conn):
    tid = kb.create_task(kanban_conn, title="x", workspace_kind="scratch", project_id="nope")
    task = kb.get_task(kanban_conn, tid)
    assert task.workspace_kind == "scratch" and task.project_id is None
