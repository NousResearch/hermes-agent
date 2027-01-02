"""A subagent that should have its own git worktree never works in the user's checkout instead.

Only the model is scripted; delegation, git and the terminal are the real ones.
"""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from agent.completion_notices.rendering import format_process_notification
from agent.subagents import worktree as sw
from tests.tools.test_delegate_child_cwd import _git, _pwd_model
from tests.tools.test_delegate_continue import _completion, _parent


@pytest.fixture
def repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git("init", "-q", "-b", "main", cwd=repo)
    (repo / "a.txt").write_text("a", encoding="utf-8")
    _git("add", "a.txt", cwd=repo)
    _git("commit", "-qm", "init", cwd=repo)
    return repo


def _run_two(folder, monkeypatch, *, isolation=True):
    """Two background subagents of a parent in *folder*: ``(results, notice text, folders they worked in)``."""
    from agent.subagents.spawn import delegate_task
    monkeypatch.setattr("agent.subagents.child_run._get_worktree_isolation", lambda: isolation)
    for module in ("agent.subagents.spawn", "agent.subagents.child_run"):
        monkeypatch.setattr(f"{module}._resolve_workspace_hint", lambda _p: str(folder))
    monkeypatch.setenv("TERMINAL_CWD", str(folder))
    build, seen = _pwd_model()
    with patch("run_agent.AIAgent", side_effect=build):
        out = json.loads(delegate_task(tasks=[{"goal": f"Print the folder you work in, part {n}", "group": "g"} for n in (1, 2)],
                                       background=True, parent_agent=_parent()))
        while (event := _completion(out["delegation_id"])).get("task_failure_notice"):
            pass  # the early word on one failed task; the unit's own result follows
    return event["results"], format_process_notification(event), [os.path.realpath(pwd) for _t, _c, pwd in seen]


def test_two_subagents_never_add_a_worktree_to_one_repository_at_the_same_time(repo, monkeypatch):
    """``git worktree add`` reads the other trees' admin files and dies on one that is half written."""
    real, inside, met = sw._run_git, [], threading.Event()

    def watched(args, *rest, **kwargs):
        if list(args[:2]) != ["worktree", "add"]:
            return real(args, *rest, **kwargs)
        inside.append(1)
        if len(inside) > 1:
            met.set()
        met.wait(timeout=2)  # the other one has every chance to get here as well
        try:
            return real(args, *rest, **kwargs)
        finally:
            inside.pop()
    monkeypatch.setattr(sw, "_run_git", watched)

    with ThreadPoolExecutor(2) as pool:
        made = list(pool.map(lambda n: sw.create_subagent_worktree(str(repo), n), "ab"))

    assert not met.is_set()
    assert all(os.path.isfile(os.path.join(info["path"], "a.txt")) for info in made)


def test_a_subagent_without_its_worktree_is_refused_and_its_sibling_runs(repo, monkeypatch):
    real, calls = sw.create_subagent_worktree, []

    def first_one_fails(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise sw.WorktreeUnavailable("fatal: the disk is on fire")
        return real(*args, **kwargs)
    monkeypatch.setattr(sw, "create_subagent_worktree", first_one_fails)

    results, notice, folders = _run_two(repo, monkeypatch)

    assert sorted(r["status"] for r in results) == ["completed", "error"]
    assert len(folders) == 1 and folders[0].startswith(os.path.realpath(repo / ".worktrees"))
    assert "the disk is on fire" in notice


def test_a_worktree_git_cannot_make_stops_the_subagent(repo, monkeypatch):
    (repo / ".worktrees").write_text("in the way", encoding="utf-8")

    results, notice, folders = _run_two(repo, monkeypatch)

    assert folders == []  # nobody ran, least of all in the checkout
    assert [r["status"] for r in results] == ["error", "error"]
    assert notice.count("Not started: delegation.worktree_isolation") == 2


def test_a_checkout_whose_repository_was_moved_is_not_taken_for_a_plain_folder(repo, monkeypatch):
    linked = repo.parent / "feature"
    _git("worktree", "add", "-q", "-b", "feature", str(linked), cwd=repo)
    repo.rename(repo.parent / "renamed")

    results, notice, folders = _run_two(linked, monkeypatch)

    assert folders == []
    assert [r["status"] for r in results] == ["error", "error"]
    assert "not a git repository" in notice


@pytest.mark.parametrize("isolation", [True, False])
def test_where_isolation_does_not_apply_the_result_says_the_folder_was_shared(tmp_path, monkeypatch, isolation):
    plain = tmp_path / "plain"
    plain.mkdir()

    results, notice, folders = _run_two(plain, monkeypatch, isolation=isolation)

    assert folders == [os.path.realpath(plain)] * 2
    assert ["shared_folder" in r for r in results] == [isolation] * 2
    assert notice.count("not in a worktree of its own") == (2 if isolation else 0)
