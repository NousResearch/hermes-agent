"""A symlinked ``<repo>/.worktrees`` keeps a worktree task anchored on its own repo.

Keeping throwaway worktrees on another volume (``<repo>/.worktrees -> /elsewhere``) is an
ordinary ``git worktree add`` setup. Dispatch used to resolve the target's parent before looking
for its repo, so it searched the link target instead: outside any repo every dispatch failed
("is not inside a git repo"), and inside another repo it built a worktree of THAT repo, the
redirect #67609 treats as route tampering. The anchor is now the repo that contains the path as
written, and a parent that physically lands in a different repo is refused.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_workspace as kbw


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.name=Test", "-c", "user.email=test@example.com",
         "-c", "commit.gpgsign=false", *args],
        check=True, capture_output=True, text=True, timeout=60,
    ).stdout.strip()


def _make_repo(path: Path) -> Path:
    path.mkdir(parents=True)
    _git(path, "init", "-b", "main")
    (path / "README.md").write_text("base\n", encoding="utf-8")
    _git(path, "add", "README.md")
    _git(path, "commit", "-m", "init")
    return path


def _dispatch(target: Path) -> tuple[list, kb.Task]:
    """One real dispatcher tick for a worktree card at *target*; returns the spawned workspaces."""
    spawned: list = []
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ship it", assignee="default", workspace_kind="worktree",
                             workspace_path=str(target), branch_name="feature-x")
        kbd.dispatch_once(conn, spawn_fn=lambda task, ws, board=None: spawned.append(ws) or 4242)
        task = kb.get_task(conn, tid)
    assert task is not None
    return spawned, task


@pytest.mark.platforms("posix")
def test_symlinked_worktrees_dir_outside_any_repo_dispatches(kanban_home, tmp_path):
    repo = _make_repo(tmp_path / "repo")
    volume = tmp_path / "volume" / "worktrees"
    volume.mkdir(parents=True)
    (repo / ".worktrees").symlink_to(volume, target_is_directory=True)
    target = repo / ".worktrees" / "feature-x"

    spawned, task = _dispatch(target)

    assert spawned == [str(target)]
    assert task.workspace_path == str(target)
    assert (volume / "feature-x" / "README.md").is_file()  # git materialized it on the volume
    common = _git(target, "rev-parse", "--path-format=absolute", "--git-common-dir")
    assert Path(common).resolve() == (repo / ".git").resolve()
    assert _git(target, "branch", "--show-current") == "feature-x"
    # A respawn re-resolves the existing worktree: it keeps the path as written, never the link
    # target, so the card stays ``<repo>/.worktrees/<id>``.
    assert kbw.resolve_workspace(task) == target


@pytest.mark.platforms("posix")
def test_symlinked_worktrees_dir_into_another_repo_is_refused(kanban_home, tmp_path):
    repo = _make_repo(tmp_path / "repo")
    other = _make_repo(tmp_path / "other")
    (other / "sub").mkdir()
    (repo / ".worktrees").symlink_to(other / "sub", target_is_directory=True)

    spawned, task = _dispatch(repo / ".worktrees" / "feature-x")

    assert spawned == []
    assert "different git repo" in (task.last_failure_error or "")
    assert not (other / "sub" / "feature-x").exists()
    assert _git(other, "branch", "--list", "feature-x") == ""
    assert _git(repo, "branch", "--list", "feature-x") == ""
