"""The branch pickers reach every branch name git accepts, not a rewritten one."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import web_git


def _git(cwd: str | Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()


@pytest.mark.parametrize("name", ["fix/#123-login", "feat/a+b", "user@topic", "fix/a--b", "功能/登录"])
def test_existing_branch_opens_under_its_own_name(tmp_path: Path, name: str) -> None:
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "--allow-empty", "-m", "init")
    _git(tmp_path, "branch", name)

    assert web_git.branch_switch(str(tmp_path), name) == {"branch": name}
    assert _git(tmp_path, "branch", "--show-current") == name
    _git(tmp_path, "switch", "-q", "main")
    tree = web_git.worktree_add(str(tmp_path), {"existingBranch": name, "ignoreDiskSpace": True})
    assert _git(tree["path"], "branch", "--show-current") == name


def test_invalid_names_are_still_cleaned_up() -> None:
    assert web_git._sanitize_branch("  wip~^:? ") == "wip"
    assert web_git._sanitize_branch("सुधार  करो//x..y") == "सुधार-करो/x.y"
