"""Checkpointing survives a worktree git cannot fully stage.

Two independent failure modes each disabled EVERY checkpoint for a working directory,
and both surfaced only as a debug log line — so rollback was dead with no visible
symptom:

* a nested ``git init``-but-never-committed project makes ``git add -A`` abort the whole
  tree (``error: '<path>' does not have a commit checked out``), and git names only ONE
  offender per attempt, so N such projects need N retries;
* a ``<index>.lock`` left behind by a killed git makes every later checkpoint for that
  project fail with ``fatal: Unable to create '<index>.lock': File exists``, permanently.
"""

import os
import subprocess
import time

import pytest

from agent.checkpoints import manager as cm

STALE_LOCK_AGE_S = 6 * 7 * 24 * 3600


def _git(*args, cwd):
    subprocess.run(
        ["git", *args], cwd=str(cwd), check=True, capture_output=True,
        env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
    )


def _nested(path, *, commit):
    """A nested repository, either seeded with a commit or left with an unborn HEAD."""
    path.mkdir()
    _git("init", "-q", "-b", "main", cwd=path)
    _git("config", "user.name", "Test", cwd=path)
    _git("config", "user.email", "test@example.invalid", cwd=path)
    (path / "main.py").write_text("x\n")
    if commit:
        _git("add", "-A", cwd=path)
        _git("commit", "-qm", "seed", cwd=path)


@pytest.fixture
def work(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "notes.txt").write_text("before\n")
    return root


def _checkpoint(work):
    """Take one checkpoint. A fresh manager: ensure_checkpoint fires once per instance."""
    mgr = cm.CheckpointManager(enabled=True)
    return mgr, mgr.ensure_checkpoint(str(work), "test")


def _tree(work, commit):
    ok, tree, _ = cm._run_git(["ls-tree", "-r", "-z", commit], cm._store_path(), str(work))
    assert ok
    return tree


def _index_lock(work, *, age_s):
    index = cm._index_path(cm._store_path(), cm._project_hash(str(work)))
    lock = index.with_name(index.name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("")
    stamp = time.time() - age_s
    os.utime(lock, (stamp, stamp))
    return lock


def test_unborn_nested_repo_does_not_block_the_snapshot(work):
    _nested(work / "tool", commit=False)
    mgr, ok = _checkpoint(work)
    assert ok, "a nested project with no commit disabled checkpointing for the whole tree"
    assert mgr.list_checkpoints(str(work))


def test_five_unborn_nested_repos_are_all_skipped(work):
    # git refuses only one offender per attempt, so every one of these costs a retry.
    for i in range(5):
        _nested(work / f"tool{i}", commit=False)
    mgr, ok = _checkpoint(work)
    assert ok
    tree = _tree(work, mgr.list_checkpoints(str(work))[0]["hash"])
    assert "notes.txt" in tree
    assert "tool0" not in tree  # an unborn repo contributes no content


def test_committed_nested_repo_is_still_tracked(work):
    # Narrowness: only an unborn HEAD is unstageable. A committed nested repo is a gitlink
    # and must stay in the snapshot, or the fix would silently drop user work.
    _nested(work / "tool", commit=True)
    mgr, ok = _checkpoint(work)
    assert ok
    assert "160000 commit " in _tree(work, mgr.list_checkpoints(str(work))[0]["hash"])


def test_stale_index_lock_does_not_disable_checkpointing(work):
    assert cm.CheckpointManager(enabled=True).ensure_checkpoint(str(work), "baseline")
    lock = _index_lock(work, age_s=STALE_LOCK_AGE_S)
    (work / "notes.txt").write_text("after\n")
    assert _checkpoint(work)[1], "a stale index lock disabled checkpointing for the tree"
    assert not lock.exists()


def test_fresh_index_lock_is_not_clobbered(work):
    # A lock young enough to belong to a live git must be left alone, even though that
    # means this checkpoint fails.
    assert cm.CheckpointManager(enabled=True).ensure_checkpoint(str(work), "baseline")
    lock = _index_lock(work, age_s=5)
    (work / "notes.txt").write_text("after\n")
    assert _checkpoint(work)[1] is False
    assert lock.exists(), "reaped a lock that may belong to a running git"
