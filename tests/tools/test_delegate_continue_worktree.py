"""An isolated child that FINISHED is continued in its own worktree, with its work as it left it, or not at all.

Finishing archives and removes the tree but keeps the branch, so making the tree again failed and the continued
child ran, and committed, in the parent's checkout. Only the model is scripted; delegation, git and the terminal
are the real ones.
"""

import json
import os
import subprocess
import sys
from unittest.mock import patch

import pytest

from tests.tools import test_delegate_child_cwd as child_cwd
from tests.tools.test_delegate_child_cwd import _own_tree, _parent, _spawn
from tests.tools.test_delegate_continue import _completion, _ScriptedModel

repo = child_cwd.repo
bound_session_key = child_cwd.bound_session_key

_GIT = "git -c user.name=t -c user.email=t@t"
_STATE = "git status --porcelain; git diff --cached --name-only; git log --format=%s; cat a.txt new.txt sub/n.txt 2>&1"
_DIRTY = "echo staged > a.txt && git add a.txt && echo edited > a.txt && echo n > new.txt && mkdir sub && echo s > sub/n.txt"
_COMMITTED = f"echo child > a.txt && {_GIT} commit -qam child"


def _out(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout


def _model(*commands):
    """Child turn N runs ``commands[N]`` in its real terminal."""
    from tools.terminal_tool import terminal_tool
    model, seen = _ScriptedModel(), []

    def build(**kw):
        child = model(**kw)
        ok = child.run_conversation.side_effect

        def run_conversation(user_message, **rest):
            seen.append(json.loads(terminal_tool(commands[len(seen)], task_id=rest.get("task_id")))["output"].strip())
            return ok(user_message, **rest)
        child.run_conversation.side_effect = run_conversation
        return child
    return build, seen


def _continue(parent, sid):
    from agent.subagents.spawn import delegate_task
    out = json.loads(delegate_task(action="continue", subagent_id=sid, message="go on", background=True,
                                   parent_agent=parent))
    if "error" not in out:
        out["completion"] = _completion(out["delegation_id"])
    return out


@pytest.mark.parametrize("work,isolation_now", [
    ("true", True), (_COMMITTED, True), (_DIRTY, True), (f"{_COMMITTED} && {_DIRTY}", False)],
    ids=["no_work", "committed", "dirty", "both_isolation_off_since"])
def test_a_finished_child_continues_in_its_own_worktree_with_its_work_unchanged(
        work, isolation_now, repo, bound_session_key, monkeypatch):
    build, seen = _model(f"{work}; {_STATE}", f"{_STATE}; pwd; git symbolic-ref --short HEAD; "
                         f"{_GIT} commit -qam second >/dev/null", f"{_STATE}; pwd")
    parent, main = _parent(), _out("rev-parse", "main", cwd=repo)
    with patch("run_agent.AIAgent", side_effect=build):
        sid = _spawn(parent, "A")
        assert not os.path.exists(_own_tree(repo, sid))
        monkeypatch.setattr("agent.subagents.child_run._get_worktree_isolation", lambda: isolation_now)
        for _ in range(2):  # the second one restores the second run's archive, not the first's
            assert "error" not in (out := _continue(parent, sid)), out

    state, pwd, branch = seen[1].rsplit("\n", 2)
    assert (state, os.path.realpath(pwd), branch) == (
        seen[0], _own_tree(repo, sid), f"hermes-subagent/subagent-{sid}"), seen
    assert os.path.realpath(seen[2].rsplit("\n", 1)[1]) == _own_tree(repo, sid)
    assert ("second" in seen[2]) == (_DIRTY in work), seen
    assert _out("rev-parse", "main", cwd=repo) == main and (repo / "a.txt").read_text(encoding="utf-8-sig") == "a"


@pytest.mark.parametrize("switch", ["switch -q main", "switch -q --detach main"])
def test_cleanup_keeps_a_continued_childs_commit_after_switching_away(repo, bound_session_key, switch):
    _out("switch", "-qc", "feature", cwd=repo)
    build, seen = _model(_COMMITTED, f"{_GIT} commit -q --allow-empty -m followup && git rev-parse HEAD && git {switch}")
    parent = _parent()
    with patch("run_agent.AIAgent", side_effect=build):
        sid = _spawn(parent, "A")
        assert "error" not in _continue(parent, sid)
    assert _out("rev-parse", f"refs/heads/hermes-subagent/subagent-{sid}", cwd=repo).strip() == seen[1].strip()


def _drop_archive(repo, tree, branch):
    _out("update-ref", "-d", f"refs/hermes/archive/{os.path.basename(tree)}", cwd=repo)


def _replace_archive(repo, tree, branch):
    from hermes_cli.worktree_archive import snapshot_worktree
    _drop_archive(repo, tree, branch)
    _out("worktree", "add", "-q", tree, branch, cwd=repo)
    snapshot_worktree(str(repo), tree, reason="review", max_untracked_mb=1)
    _out("worktree", "remove", "--force", tree, cwd=repo)


def _other_tree(repo, tree, branch):
    _out("worktree", "add", "-q", tree, "-b", "someone-else", cwd=repo)


def _branch_moved(repo, tree, branch):
    _out("branch", "-f", branch, "main", cwd=repo)


@pytest.mark.parametrize("work,spoil,reason", [
    (_COMMITTED, _drop_archive, "no archive"), (_COMMITTED, _replace_archive, "different snapshot"),
    (_COMMITTED, _other_tree, "is occupied"), (_COMMITTED, _branch_moved, "moved since the archive"),
    (f"{_COMMITTED} && git switch -c review", None, "does not match")])
def test_a_worktree_that_cannot_be_given_back_refuses_the_continue_and_touches_nothing(
        work, spoil, reason, repo, bound_session_key):
    build, seen = _model(f"{work} && {_DIRTY}", f"{_GIT} commit -q --allow-empty -m escaped")
    parent = _parent()
    with patch("run_agent.AIAgent", side_effect=build):
        sid = _spawn(parent, "A")
        if spoil:
            spoil(repo, _own_tree(repo, sid), f"hermes-subagent/subagent-{sid}")
        before = _out("for-each-ref", cwd=repo), _out("worktree", "list", cwd=repo), _out("status", "-s", cwd=repo)
        for _ in range(2):  # refused, and still claimable: the reason stays the same
            assert reason in _continue(parent, sid).get("error", "")
        assert before == (_out("for-each-ref", cwd=repo), _out("worktree", "list", cwd=repo),
                          _out("status", "-s", cwd=repo))
    assert len(seen) == 1


@pytest.mark.parametrize("work", [_DIRTY, f"git switch -qc other && {_DIRTY}"], ids=["own_branch", "switched_branch"])
def test_a_kept_worktree_with_a_running_preview_server_is_continued(work, repo, bound_session_key):
    """A process working in a finished child's tree keeps the tree; neither it nor a branch the child
    switched to there is a reason to refuse the child."""
    build, seen = _model(work, "cat new.txt; pwd")
    parent, preview = _parent(), []

    def finished(*args, **kwargs):  # still running when the child finishes, as a server it started would be
        preview.append(subprocess.Popen([sys.executable, "-c", "input()"], cwd=args[0]["path"], stdin=subprocess.PIPE))
        return finalize(*args, **kwargs)
    from agent.subagents import worktree
    finalize = worktree.finalize_subagent_worktree
    with patch("run_agent.AIAgent", side_effect=build), patch.object(worktree, "finalize_subagent_worktree", finished):
        try:
            sid = _spawn(parent, "A")
            tree = _own_tree(repo, sid)
            assert os.path.isdir(tree)
            assert "error" not in (out := _continue(parent, sid)), out
            assert preview[0].poll() is None
        finally:
            for proc in preview:
                proc.communicate(b"\n")
    assert seen[1].splitlines()[0] == "n" and os.path.realpath(seen[1].splitlines()[-1]) == tree


@pytest.mark.parametrize("work", ["true", f"{_COMMITTED} && {_DIRTY}"], ids=["no_work", "both"])
def test_a_continue_refused_after_its_worktree_was_restored_can_be_retried(work, repo, bound_session_key, monkeypatch):
    from agent.subagents import background
    build, seen = _model(f"{work}; {_STATE}", f"{_STATE}; pwd")
    parent, register = _parent(), background._register_dispatch
    refused = {"status": "rejected", "reason": background.ADMISSION_FAILED, "error": background.ADMISSION_ERROR}
    with patch("run_agent.AIAgent", side_effect=build):
        sid = _spawn(parent, "A")
        monkeypatch.setattr(background, "_register_dispatch", lambda *a, **k: (0, refused))
        assert background.ADMISSION_ERROR in _continue(parent, sid)["error"]
        monkeypatch.setattr(background, "_register_dispatch", register)
        assert "error" not in (out := _continue(parent, sid)), out
    state, pwd = seen[1].rsplit("\n", 1)
    assert (state, os.path.realpath(pwd)) == (seen[0], _own_tree(repo, sid)), seen
