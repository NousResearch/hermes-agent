"""``hermes worktree prune --emergency`` against real git repositories.

On a full disk the first thing reclaimed must need no free space and must not be work: the
git-ignored dependency directories of idle trees. Everything a tree holds that is not
reinstallable (edits, untracked files, other ignored output) stays exactly where it was.
"""

import argparse
import os
import subprocess
import time

import pytest

from hermes_cli.subcommands.worktree import build_worktree_parser

_DEPS = ("node_modules/left-pad/index.js", ".venv/bin/python", "pkg/__pycache__/mod.pyc")


def _git(args, cwd):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    result = subprocess.run(["git", *args], capture_output=True, text=True, cwd=str(cwd), env=env, check=False)
    assert result.returncode == 0, f"git {args} failed: {result.stderr}"


def _tree(repo, name, *, deps=True):
    tree = repo / ".worktrees" / name
    _git(["worktree", "add", str(tree), "-b", f"hermes/{name}"], repo)
    for rel in _DEPS if deps else ():
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        (tree / rel).write_text("reinstallable\n")
    return tree


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    repo = tmp_path / "repo"
    _git(["init", "-b", "main", str(repo)], tmp_path)
    (repo / ".gitignore").write_text("node_modules/\n.venv/\n__pycache__/\nbuild/\n.worktrees/\n")
    (repo / "pkg").mkdir()
    (repo / "pkg" / "mod.py").write_text("x = 1\n")
    _git(["add", "."], repo)
    _git(["commit", "-m", "init"], repo)
    return repo


def _prune_emergency(*extra):
    parser = argparse.ArgumentParser()
    build_worktree_parser(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["worktree", "prune", "--emergency", *extra])
    return args.func(args)


def test_only_reinstallable_directories_of_idle_trees_are_deleted(repo):
    idle = _tree(repo, "hermes-idle")
    (idle / "pkg" / "mod.py").write_text("x = 'unsaved edit'\n")   # tracked, modified
    (idle / "notes.txt").write_text("untracked work\n")
    (idle / "build").mkdir()
    (idle / "build" / "report.html").write_text("ignored, but not a dependency store\n")
    live = _tree(repo, "hermes-live")
    _git(["worktree", "lock", "--reason", f"hermes pid={os.getpid()}", str(live)], repo)
    kanban = _tree(repo, "t_0a1b2c")
    # ``.worktreeinclude`` links a tree's ``node_modules`` to the checkout's own: never deleted through.
    (repo / "node_modules").mkdir()
    (repo / "node_modules" / "own.js").write_text("the checkout's own install\n")
    linked = _tree(repo, "hermes-linked", deps=False)
    (linked / "pkg" / "mod.py").write_text("x = 'unsaved edit'\n")  # keeps the tree through the reclaim that follows
    (linked / "node_modules").symlink_to(repo / "node_modules", target_is_directory=True)

    assert _prune_emergency("--repo", str(repo)) == 0

    assert not any((idle / rel).exists() for rel in _DEPS)
    assert (idle / "pkg" / "mod.py").read_text() == "x = 'unsaved edit'\n"
    assert (idle / "notes.txt").exists() and (idle / "build" / "report.html").exists()
    assert all((kept / rel).exists() for kept in (live, kanban) for rel in _DEPS)
    assert (linked / "node_modules").is_symlink() and (repo / "node_modules" / "own.js").exists()


def test_a_dry_run_lists_what_it_would_delete_and_deletes_nothing(repo, capsys):
    tree = _tree(repo, "hermes-idle")
    assert _prune_emergency("--dry-run", "--repo", str(repo)) == 0
    assert "would delete hermes-idle/node_modules" in capsys.readouterr().out
    assert all((tree / rel).exists() for rel in _DEPS)


def test_a_tree_old_enough_to_prune_is_still_old_once_its_dependencies_are_gone(repo):
    """Deleting ``node_modules`` stamps the tree's directory, which is what the prune ages trees by."""
    tree = _tree(repo, "hermes-old")
    month_ago = time.time() - 30 * 86400
    os.utime(tree, (month_ago, month_ago))
    assert _prune_emergency("--older-than", "7", "--repo", str(repo)) == 0
    assert not tree.exists()


def test_a_repository_inside_a_dependency_folder_keeps_the_folder_and_its_tree(repo, capsys):
    """``pip install -e git+...`` clones into ``.venv/src/<pkg>``: its commits may exist nowhere else."""
    tree = _tree(repo, "hermes-editable")
    editable = tree / ".venv" / "src" / "pkg"
    _git(["init", "-b", "main", str(editable)], tree)
    (editable / "fix.py").write_text("private work\n")
    _git(["add", "."], editable)
    _git(["commit", "-m", "private, never pushed"], editable)

    assert _prune_emergency("--repo", str(repo)) == 0

    assert (editable / "fix.py").exists() and (editable / ".git").is_dir()
    assert "hermes-editable/.venv" in capsys.readouterr().out
    assert not (tree / "node_modules").exists()  # the rest of the tree's dependencies still go


def test_branches_only_cannot_be_turned_into_a_tree_prune(repo, capsys):
    """``--branches-only`` promises to leave worktrees alone; ``--emergency`` removes them."""
    tree = _tree(repo, "hermes-idle")
    assert _prune_emergency("--branches-only", "--repo", str(repo)) == 1
    assert "--branches-only" in capsys.readouterr().out
    assert all((tree / rel).exists() for rel in _DEPS)


def test_it_reaches_every_repo_on_record_when_run_outside_a_repository(repo, tmp_path, monkeypatch):
    """Whoever hits a full disk is rarely standing in the repo whose worktrees filled it."""
    from hermes_cli.worktree_registry import record_worktree_repo

    tree = _tree(repo, "hermes-idle")
    record_worktree_repo(str(repo))
    monkeypatch.chdir(tmp_path)
    assert _prune_emergency() == 0
    assert not (tree / "node_modules").exists()
