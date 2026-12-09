"""Kanban <-> Projects integration: project-linked tasks get a deterministic
worktree path + branch instead of the random ``wt/<task-id>`` fallback."""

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


def _make_project(name="Web App", repo="/tmp/webapp"):
    with pdb.connect_closing() as pc:
        pid = pdb.create_project(pc, name=name, folders=[repo])
        return pdb.get_project(pc, pid)


def test_project_linked_task_gets_deterministic_worktree_and_branch(kanban_conn):
    proj = _make_project()
    tid = kb.create_task(kanban_conn, title="Add login", project_id=proj.slug)
    task = kb.get_task(kanban_conn, tid)

    assert task.project_id == proj.id
    assert task.workspace_kind == "worktree"
    # Worktree dir anchored under the project's primary repo, keyed on task id.
    assert task.workspace_path == os.path.join(proj.primary_path, ".worktrees", tid)
    # Deterministic branch: <slug>/<task-id>-<title-slug>. NOT a random wt/...
    assert task.branch_name == f"{proj.slug}/{tid}-add-login"
    assert not task.branch_name.startswith("wt/")


def test_explicit_branch_overrides_project_default(kanban_conn):
    proj = _make_project()
    tid = kb.create_task(
        kanban_conn,
        title="x",
        project_id=proj.slug,
        workspace_kind="worktree",
        branch_name="feature/custom",
    )
    task = kb.get_task(kanban_conn, tid)
    assert task.branch_name == "feature/custom"


def test_unlinked_task_unchanged(kanban_conn):
    tid = kb.create_task(kanban_conn, title="plain")
    task = kb.get_task(kanban_conn, tid)

    assert task.project_id is None
    assert task.workspace_kind == "scratch"
    # No branch is persisted — the worker still owns the wt/<id> fallback for
    # genuinely ad-hoc worktree tasks, but unlinked scratch tasks have none.
    assert task.branch_name is None


@pytest.mark.parametrize("child_kind,child_path", [
    ("dir", "other"), ("dir", "relative/repo"), ("scratch", "repo"), ("worktree", "repo"),
])
def test_dir_source_task_links_only_a_dir_child_in_the_same_directory(
        tmp_path, monkeypatch, child_kind, child_path):
    """The DB boundary re-checks the handoff: a direct ``create_task`` caller naming a ``dir``
    source task cannot attach its project to another, relative or non-``dir`` workspace (and a
    scratch child is not upgraded into a project worktree)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (tmp_path / "other").mkdir()
    path = child_path if child_path.startswith("relative") else str(tmp_path / child_path)
    for name in ("home-owner", "home-filer"):
        (tmp_path / name).mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home-owner"))
    conn = kbc.connect(db_path=tmp_path / "kanban.db")
    try:
        with pdb.connect_closing() as pconn:
            project_id = pdb.create_project(pconn, name="Governed", primary_path=str(repo))
        parent = kb.create_task(conn, title="steward card", project_id=project_id,
                                workspace_kind="dir", workspace_path=str(repo))
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home-filer"))
        child = kb.get_task(conn, kb.create_task(
            conn, title="child", project_id=project_id, project_source_task_id=parent,
            workspace_kind=child_kind, workspace_path=path))
        assert (child.project_id, child.workspace_kind, child.workspace_path, child.branch_name) == (
            None, child_kind, path, None)
    finally:
        conn.close()
