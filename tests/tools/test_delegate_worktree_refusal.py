"""A subagent that should have its own git worktree never works in the user's checkout instead.

Only the model is scripted; delegation, git and the terminal are the real ones.
"""

import errno
import json
import os
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

import hermes_cli.auth
from agent.completion_notices.rendering import format_process_notification
from agent.subagents import worktree as sw
from tests.tools.test_delegate_child_cwd import _git, _pwd_model
from tests.tools.test_delegate_continue import _completion, _parent, full_pool


@pytest.fixture
def repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git("init", "-q", "-b", "main", cwd=repo)
    (repo / "a.txt").write_text("a", encoding="utf-8")
    _git("add", "a.txt", cwd=repo)
    _git("commit", "-qm", "init", cwd=repo)
    return repo


def _run_two(folder, monkeypatch, *, isolation=True, dispatched=lambda _out: None):
    """Two background subagents of a parent in *folder*: ``(results, notice text, folders they worked in)``.
    *dispatched* runs once the call returned."""
    from agent.subagents.spawn import delegate_task
    monkeypatch.setattr("agent.subagents.child_run._get_worktree_isolation", lambda: isolation)
    for module in ("agent.subagents.spawn", "agent.subagents.child_run"):
        monkeypatch.setattr(f"{module}._resolve_workspace_hint", lambda _p: str(folder))
    monkeypatch.setenv("TERMINAL_CWD", str(folder))
    build, seen = _pwd_model()
    with patch("run_agent.AIAgent", side_effect=build):
        out = json.loads(delegate_task(tasks=[{"goal": f"Print the folder you work in, part {n}", "group": "g"} for n in (1, 2)],
                                       background=True, parent_agent=_parent()))
        dispatched(out)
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


def test_a_subagent_that_waited_for_a_slot_is_refused_when_its_checkout_is_gone(repo, monkeypatch, full_pool):  # health: allow F811 -- pytest injects the imported full_pool fixture by parameter name
    release = full_pool()

    def remove_then_free_the_slot(out):
        assert out["queued"] is True
        shutil.rmtree(repo)
        release.set()

    results, notice, folders = _run_two(repo, monkeypatch, dispatched=remove_then_free_the_slot)

    assert folders == []
    assert [r["status"] for r in results] == ["error", "error"]
    assert "where this was delegated, is gone" in notice


def _empty(path):
    path.write_bytes(b"")


@pytest.mark.parametrize("damage", [
    lambda git: _empty(git / "HEAD"),
    lambda git: (git / "HEAD").unlink(),
    lambda git: _empty(git / "refs" / "heads" / "main"),  # a crash while the branch was written
], ids=["empty HEAD", "no HEAD", "empty branch"])
@pytest.mark.parametrize("around", [False, True], ids=["alone", "inside another repository"])
def test_a_damaged_checkout_is_not_taken_for_a_plain_folder(repo, monkeypatch, damage, around):
    if around:
        _git("init", "-q", cwd=repo.parent)
        _git("commit", "-q", "--allow-empty", "-m", "outer", cwd=repo.parent)
    damage(repo / ".git")
    (repo / "src").mkdir()

    results, _notice, folders = _run_two(repo / "src", monkeypatch)

    assert folders == []
    assert [r["status"] for r in results] == ["error", "error"]


@pytest.mark.parametrize("content", [None, "notes.txt"])
def test_a_git_folder_that_is_no_repository_does_not_stop_the_subagents_below_it(tmp_path, monkeypatch, content):
    (tmp_path / ".git").mkdir()
    if content:
        (tmp_path / ".git" / content).write_text("x", encoding="utf-8")
    plain = tmp_path / "plain"
    plain.mkdir()

    results, _notice, folders = _run_two(plain, monkeypatch)

    assert folders == [os.path.realpath(plain)] * 2
    assert all("shared_folder" in r for r in results)


def _away_with_a_staged_draft(repo, tree, branch):
    """*tree*, a worktree of the user with a staged version that is nowhere else, on a drive that is away."""
    _git("worktree", "add", "-q", "-b", branch, str(tree), cwd=repo)
    (tree / "draft").write_text("staged", encoding="utf-8")
    _git("add", "draft", cwd=tree)
    (tree / "draft").write_text("edited", encoding="utf-8")
    return tree.rename(repo.parent / "away")


def test_a_failed_worktree_leaves_the_users_absent_worktrees_alone(repo):
    tree = repo.parent / "drive"
    away = _away_with_a_staged_draft(repo, tree, "mine")
    _git("branch", "hermes-subagent", cwd=repo)  # no branch hermes-subagent/... can be made beside it

    with pytest.raises(sw.WorktreeUnavailable, match="hermes-subagent"):
        sw.create_subagent_worktree(str(repo), "x")

    away.rename(tree)
    assert subprocess.check_output(["git", "show", ":draft"], cwd=tree) == b"staged"


def test_a_worktree_entry_another_git_left_half_written_is_named_as_the_cause(repo):
    entry = repo / ".git" / "worktrees" / "killed"
    entry.mkdir(parents=True)
    (entry / "gitdir").write_text("/nowhere/.git\n", encoding="utf-8")
    (entry / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    _empty(entry / "commondir")

    with pytest.raises(sw.WorktreeUnavailable, match="killed/commondir"):
        sw.create_subagent_worktree(str(repo), "x")

    assert subprocess.check_output(["git", "for-each-ref", "refs/heads/hermes-subagent"], cwd=repo) == b""
    _git("worktree", "prune", cwd=repo)
    assert sw.create_subagent_worktree(str(repo), "x")


def test_a_worktree_registered_at_the_subagents_path_is_not_replaced(repo):
    tree = repo / ".worktrees" / "subagent-x"
    away = _away_with_a_staged_draft(repo, tree, "mine")
    _git("worktree", "lock", str(tree), cwd=repo)

    with pytest.raises(sw.WorktreeUnavailable, match="still has a worktree registered"):
        sw.create_subagent_worktree(str(repo), "x")

    away.rename(tree)
    assert subprocess.check_output(["git", "show", ":draft"], cwd=tree) == b"staged"


@pytest.mark.parametrize(("error", "made"), [(errno.ENOLCK, True), (errno.ENOSYS, True), (errno.EIO, False)])
def test_a_filesystem_without_file_locks_still_gets_worktrees(repo, monkeypatch, error, made):
    real = hermes_cli.auth._kernel_lock

    def kernel_lock(file, *args):
        if os.path.basename(file.name) == sw._ADD_LOCK:
            raise OSError(error, os.strerror(error))
        return real(file, *args)
    monkeypatch.setattr(hermes_cli.auth, "_kernel_lock", kernel_lock)

    if made:
        assert os.path.isfile(os.path.join(sw.create_subagent_worktree(str(repo), "x")["path"], "a.txt"))
    else:
        with pytest.raises(OSError, match=os.strerror(error)):
            sw.create_subagent_worktree(str(repo), "x")


@pytest.mark.parametrize("isolation", [True, False])
def test_where_isolation_does_not_apply_the_result_says_the_folder_was_shared(tmp_path, monkeypatch, isolation):
    plain = tmp_path / "plain"
    plain.mkdir()

    results, notice, folders = _run_two(plain, monkeypatch, isolation=isolation)

    assert folders == [os.path.realpath(plain)] * 2
    assert ["shared_folder" in r for r in results] == [isolation] * 2
    assert notice.count("not in a worktree of its own") == (2 if isolation else 0)
