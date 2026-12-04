"""Worktree maintenance while the tree directories are away wholesale (the disk that holds
``<repo>/.worktrees`` is not mounted): commits that exist nowhere else must survive, and no side
effect may unregister a tree that is only out of sight."""

import os
import subprocess
import time
from pathlib import Path

import pytest

from hermes_cli.tui_worktree_resume import record_tui_worktree, recreate_tui_worktree
from hermes_constants_scratch import prune_idle_entries


def _git(cwd, *args, stdin=None):
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True,
                          input=stdin).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@t")
    _git(root, "config", "user.name", "t")
    (root / "f.txt").write_text("x\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    _git(tmp_path, "clone", "-q", "--bare", str(root), "origin.git")
    _git(root, "remote", "add", "origin", str(tmp_path / "origin.git"))
    _git(root, "fetch", "-q", "origin")
    return root


def _tree_with_commit(repo, name):
    wt = repo / ".worktrees" / name
    _git(repo, "worktree", "add", "-q", str(wt), "-b", f"hermes/{name}")
    (wt / "work.txt").write_text(name)
    _git(wt, "add", "-A")
    _git(wt, "commit", "-qm", f"work in {name}")
    return wt, _git(wt, "rev-parse", "HEAD")


def _unmount(repo) -> Path:
    """The trees vanish and an empty mount point stays, as when their disk is not mounted."""
    away = repo.parent / "unmounted"
    (repo / ".worktrees").rename(away)
    (repo / ".worktrees").mkdir()
    return away


def test_branch_left_without_a_tree_keeps_its_unpushed_commits_restorable(repo):
    from hermes_cli.worktree_archive import restore_archive
    from hermes_cli.worktree_ops import _prune_orphaned_branches

    _tree_with_commit(repo, "hermes-pushed00")
    _git(repo, "push", "-q", "origin", "hermes/hermes-pushed00")
    _, unpushed_tip = _tree_with_commit(repo, "hermes-local000")
    _unmount(repo)
    _git(repo, "worktree", "prune")  # anything's blanket prune: both branches now have no tree

    _prune_orphaned_branches(str(repo))

    assert "hermes/hermes-pushed00" not in _git(repo, "branch", "--format=%(refname:short)").split()
    assert _git(repo, "for-each-ref", "--contains", unpushed_tip), "the only ref to unpushed commits is gone"
    restored = restore_archive(str(repo), "hermes-local000", target=repo.parent / "restored")
    assert _git(restored["path"], "rev-parse", "HEAD") == unpushed_tip
    assert _git(restored["path"], "status", "--porcelain") == ""
    assert (Path(restored["path"]) / "work.txt").read_text() == "hermes-local000"


def test_failed_add_and_repack_leave_out_of_sight_trees_registered(repo, monkeypatch):
    from hermes_cli import worktree_ops

    trees = [_tree_with_commit(repo, "hermes-local000"), _tree_with_commit(repo, "named")]
    away = _unmount(repo)
    for i in range(3):  # one pack per commit, so the repack branch of pack maintenance runs
        _git(repo, "commit", "-q", "--allow-empty", "-m", f"c{i}")
        _git(repo, "pack-objects", "-q", str(repo / ".git" / "objects" / "pack" / f"tpack{i}"),
             stdin=_git(repo, "rev-parse", "HEAD") + "\n")
    monkeypatch.setattr(worktree_ops, "_PACK_SPRAWL_THRESHOLD", 2)

    worktree_ops._cleanup_failed_worktree_add(str(repo), repo / ".worktrees" / "hermes-new00000",
                                              "hermes/hermes-new00000")
    # The launch path under the name of a tree that is out of sight: this add cannot succeed.
    assert worktree_ops._setup_worktree(repo_root=str(repo), sync_base=False, name="named") is None
    # Resuming a session whose tree is out of sight leaves it for the disk to bring back.
    record_tui_worktree({"path": str(trees[1][0]), "branch": "hermes/named", "repo_root": str(repo)})
    assert recreate_tui_worktree(str(trees[1][0]), "session-1") is None
    # Scratch pruning releases the registration of the idle scratch tree it deletes, and only that.
    job = repo.parent / "scratch" / "job"
    _git(repo, "worktree", "add", "-q", str(job / "tree"), "-b", "scratch-job")
    old = time.time() - 40 * 86400
    for path in [*sorted(job.rglob("*"), reverse=True), job]:
        os.utime(path, (old, old), follow_symlinks=False)
    assert prune_idle_entries(job.parent, 1, frozenset()) == 1
    worktree_ops._maintain_pack_health(str(repo))
    worktree_ops._prune_orphaned_branches(str(repo))

    (repo / ".worktrees").rmdir()
    away.rename(repo / ".worktrees")  # the disk is back
    listed = [Path(line[len("worktree "):]).resolve()
              for line in _git(repo, "worktree", "list", "--porcelain").splitlines() if line.startswith("worktree ")]
    assert (job / "tree").resolve() not in listed, "the deleted scratch tree is still registered"
    for wt, tip in trees:
        assert wt.resolve() in listed, "a tree whose directory was only out of sight lost its registration"
        assert _git(wt, "rev-parse", "HEAD") == tip
        assert _git(wt, "status", "--porcelain", "--branch") == f"## hermes/{wt.name}"
