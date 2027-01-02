"""``kanban.refuse_dir_main_checkout`` keeps ``dir`` cards out of a git repo's main checkout."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban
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
    _set_guard(home, True)
    return home


def _set_guard(home: Path, enabled: bool) -> None:
    (home / "config.yaml").write_text(
        f"kanban:\n  refuse_dir_main_checkout: {str(enabled).lower()}\n", encoding="utf-8",
    )


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for args in (
        ["init", "-b", "main", str(repo)],
        ["-C", str(repo), "config", "user.email", "kanban@example.com"],
        ["-C", str(repo), "config", "user.name", "Kanban Test"],
        ["-C", str(repo), "commit", "--allow-empty", "-m", "init"],
    ):
        subprocess.run(["git", *args], check=True, capture_output=True, text=True)


def _create_workspace_task(conn, *, kind: str, path: str | None, title: str):
    tid = kb.create_task(
        conn, title=title, workspace_kind=kind, workspace_path=path,
    )
    task = kb.get_task(conn, tid)
    assert task is not None
    return task


def test_dir_workspace_refuses_git_main_checkout(kanban_home, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    with kbc.connect() as conn:
        task = _create_workspace_task(
            conn, kind="dir", path=str(repo), title="dirty main",
        )
        with pytest.raises(ValueError, match="main checkout of git repo") as exc:
            kbw.resolve_workspace(task)
    message = str(exc.value)
    assert str(repo.resolve()) in message
    assert "workspace_kind=worktree" in message


def test_dir_workspace_refuses_subdir_of_git_main_checkout(
    kanban_home, tmp_path, monkeypatch,
):
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    sub = repo / "src"
    sub.mkdir()
    missing = repo / "not-created-yet"
    with kbc.connect() as conn:
        existing = _create_workspace_task(
            conn, kind="dir", path=str(sub), title="dirty subdir",
        )
        absent = _create_workspace_task(
            conn, kind="dir", path=str(missing), title="dirty missing child",
        )
        with pytest.raises(ValueError, match="main checkout of git repo"):
            kbw.resolve_workspace(existing)
        with pytest.raises(ValueError, match="main checkout of git repo"):
            kbw.resolve_workspace(absent)
    assert not missing.exists()


def test_dir_workspace_allows_linked_worktree(kanban_home, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    linked = tmp_path / "linked"
    subprocess.run(
        [
            "git", "-C", str(repo), "worktree", "add",
            "-b", "wt-allow", str(linked), "HEAD",
        ],
        check=True, capture_output=True, text=True,
    )
    nested = linked / "pkg"
    nested.mkdir()
    with kbc.connect() as conn:
        root_task = _create_workspace_task(
            conn, kind="dir", path=str(linked), title="linked root",
        )
        nested_task = _create_workspace_task(
            conn, kind="dir", path=str(nested), title="linked nested",
        )
        assert kbw.resolve_workspace(root_task) == linked
        assert kbw.resolve_workspace(nested_task) == nested


def test_dir_workspace_allows_non_git_dir(kanban_home, tmp_path, monkeypatch):
    folder = tmp_path / "plain"
    folder.mkdir()
    with kbc.connect() as conn:
        task = _create_workspace_task(
            conn, kind="dir", path=str(folder), title="plain dir",
        )
        assert kbw.resolve_workspace(task) == folder


def test_scratch_and_worktree_ignore_dir_main_checkout_guard(
    kanban_home, tmp_path, monkeypatch,
):
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    with kbc.connect() as conn:
        scratch = _create_workspace_task(
            conn, kind="scratch", path=None, title="scratch",
        )
        scratch_on_repo = _create_workspace_task(
            conn, kind="scratch", path=str(repo), title="scratch on repo",
        )
        worktree = _create_workspace_task(
            conn, kind="worktree", path=str(repo), title="worktree",
        )
        scratch_ws = kbw.resolve_workspace(scratch)
        assert kbw.resolve_workspace(scratch_on_repo) == repo
        worktree_ws = kbw.resolve_workspace(worktree)
    assert scratch_ws.is_dir()
    assert scratch_ws.name == scratch.id
    assert worktree_ws == repo / ".worktrees" / worktree.id
    assert (worktree_ws / ".git").is_file()


def test_dir_workspace_git_probe_timeout_fails_open(kanban_home, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    with kbc.connect() as conn:
        main_task = _create_workspace_task(
            conn, kind="dir", path=str(repo), title="reject main checkout",
        )
        # The same test must fail on the PR's merge base, which has no guard.
        with pytest.raises(ValueError, match="main checkout of git repo"):
            kbw.resolve_workspace(main_task)

        plain = tmp_path / "plain-new-folder"
        plain_task = _create_workspace_task(
            conn, kind="dir", path=str(plain), title="allow failed git probe",
        )

        def stalled_git(*_args, timeout):
            assert timeout == 30  # Production timeout, not a shortened test limit.
            raise subprocess.TimeoutExpired(cmd=["git", "rev-parse"], timeout=timeout)

        monkeypatch.setattr(kbw, "_git", stalled_git)
        assert kbw.resolve_workspace(plain_task) == plain
    assert plain.is_dir()


@pytest.mark.parametrize("configured", [False, None])
def test_dir_workspace_allows_main_checkout_by_default(kanban_home, tmp_path, configured):
    if configured is None:
        (kanban_home / "config.yaml").unlink()
    else:
        _set_guard(kanban_home, configured)
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    with kbc.connect() as conn:
        task = _create_workspace_task(conn, kind="dir", path=str(repo), title="shared")
        assert kbw.resolve_workspace(task) == repo


def _claim_manually(conn, task_id: str) -> None:
    assert kanban._cmd_claim(argparse.Namespace(task_id=task_id, ttl=None)) == 1


def _claim_by_dispatcher(conn, task_id: str) -> None:
    def spawn(*_args, **_kwargs):
        pytest.fail("a refused card must not spawn a worker")

    kbd.dispatch_once(conn, spawn_fn=spawn)


@pytest.mark.parametrize("claim", [_claim_manually, _claim_by_dispatcher])
def test_refused_workspace_leaves_no_running_card_or_open_run(
    kanban_home, tmp_path, monkeypatch, claim,
):
    monkeypatch.setattr("hermes_cli.profiles.profile_exists", lambda _name: True)
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="refused", assignee="worker", workspace_kind="dir", workspace_path=str(repo),
        )
        claim(conn, tid)
        task = kb.get_task(conn, tid)
        runs = kb.list_runs(conn, tid)
    assert task is not None
    assert (task.status, task.claim_lock, task.current_run_id) == ("ready", None, None)
    assert "main checkout of git repo" in (task.last_failure_error or "")
    assert [(run.outcome, run.ended_at is not None) for run in runs] == [("spawn_failed", True)]
