"""The startup worktree pass and the worktree-less ``hermes/hermes-*`` branches it finds.

A branch is worktree-less before its work is done (the ref exists before its tree, and a tree
can be reaped on an earlier pass), so being an orphan must never be enough to delete it. The
branch lives as long as the session recorded on it; one nobody owns waits out the age gate;
and no verdict deletes a branch holding commits no remote or local trunk has.
"""

import os
import subprocess
import time
from pathlib import Path

from hermes_cli import worktree_ops
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope

OLD = {"GIT_AUTHOR_DATE": "2026-01-01T00:00:00+00:00", "GIT_COMMITTER_DATE": "2026-01-01T00:00:00+00:00"}


def _git(repo, *args, env=None):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True,
                          env={**os.environ, **(env or {})}).stdout.strip()


def _repo(tmp_path, trunk):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", trunk)
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "T")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "base", env=OLD)
    return repo


def _session(home, session_id, *, archived=False):
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession(session_id=session_id, source="cli"))
        if archived:
            store.sessions.set_archived(session_id, True)


def _backdate(repo, branch):
    days_ago = time.time() - 5 * 86400
    os.utime(repo / ".git" / "logs" / "refs" / "heads" / branch, (days_ago, days_ago))


def _session_lane(repo, monkeypatch, session_id, *, work=False):
    """A ``-w`` lane created by *session_id*, left worktree-less as the exit notice's
    ``git worktree remove --force`` leaves it."""
    monkeypatch.setenv("HERMES_SESSION_ID", session_id)
    info = worktree_ops._setup_worktree(str(repo), sync_base=False)
    monkeypatch.delenv("HERMES_SESSION_ID")
    assert info is not None
    if work:
        (Path(info["path"]) / "work.txt").write_text("session work\n")
        _git(info["path"], "add", "work.txt")
        _git(info["path"], "commit", "-q", "-m", "session work")
    _git(repo, "worktree", "remove", "--force", "--force", info["path"])
    return info["branch"]


def _branches(repo):
    return set(_git(repo, "branch", "--format=%(refname:short)").split())


def test_an_orphan_branch_lives_as_long_as_its_owning_session(tmp_path, monkeypatch):
    repo = _repo(tmp_path, "main")
    runner_home = Path(os.environ["HERMES_HOME"])
    owner_home = tmp_path / "other-profile"
    owner_home.mkdir()

    # Created by a session another profile has since archived: that profile's store decides,
    # not the one running the pass, so it is reaped however fresh.
    monkeypatch.setenv("HERMES_HOME", str(owner_home))
    _session(owner_home, "done", archived=True)
    done = _session_lane(repo, monkeypatch, "done")
    monkeypatch.setenv("HERMES_HOME", str(runner_home))
    _session(runner_home, "live")
    live = _session_lane(repo, monkeypatch, "live")  # live owner: kept however idle
    _backdate(repo, live)
    unknown = _session_lane(repo, monkeypatch, "no-row-yet")  # unresolvable owner: kept at any age
    _backdate(repo, unknown)
    _git(repo, "branch", "hermes/hermes-unowned-fresh")
    _git(repo, "branch", "hermes/hermes-unowned-old")
    _backdate(repo, "hermes/hermes-unowned-old")

    worktree_ops._prune_stale_worktree_trees(str(repo), 24)

    left = _branches(repo)
    assert {live, unknown, "hermes/hermes-unowned-fresh"} <= left
    assert done not in left and "hermes/hermes-unowned-old" not in left


def test_an_orphan_branch_holding_unpushed_commits_is_never_reaped(tmp_path, monkeypatch):
    """No remote, trunk ``master``: the local trunk is what counts as already-kept."""
    repo = _repo(tmp_path, "master")
    _session(Path(os.environ["HERMES_HOME"]), "done", archived=True)
    finished = _session_lane(repo, monkeypatch, "done", work=True)
    _git(repo, "branch", "hermes/hermes-redundant")
    _backdate(repo, "hermes/hermes-redundant")
    _git(repo, "checkout", "-q", "-b", "hermes/hermes-unowned-work")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "unowned work", env=OLD)
    _git(repo, "checkout", "-q", "master")
    _backdate(repo, "hermes/hermes-unowned-work")

    worktree_ops._prune_stale_worktree_trees(str(repo), 24)

    left = _branches(repo)
    assert {finished, "hermes/hermes-unowned-work"} <= left
    assert "hermes/hermes-redundant" not in left
