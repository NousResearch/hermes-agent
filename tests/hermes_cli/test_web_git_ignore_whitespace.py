"""Review can hide whitespace-only differences on a remote gateway, as the Electron reads do.

A reindented function with one changed condition: the display diff keeps only the logic edit, a
whitespace-only file reads as empty (never as an all-add of an untracked file), and the changed-file
counts stay raw.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from hermes_cli import web_git

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git required")

BEFORE = "function guard(x) {\n  if (x > 0) {\n    return x\n  }\n  return 0\n}\n"
AFTER = "function guard(x) {\n    if (x >= 0) {\n        return x\n    }\n    return 0\n}\n"


def _git(repo: Path, *args: str) -> None:
    env = {"HOME": str(repo.parent), "PATH": os.environ["PATH"], "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull}
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, env=env)


def _changed(diff: str) -> list[str]:
    return [line for line in diff.splitlines() if line[:1] in "+-" and line[:3] not in ("+++", "---")]


def test_review_diff_hides_whitespace_only_changes_on_request(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.invalid")
    (repo / "guard.js").write_text(BEFORE)
    (repo / "spaces.js").write_text(BEFORE)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    (repo / "guard.js").write_text(AFTER)
    (repo / "spaces.js").write_text(BEFORE.replace("  ", "\t"))
    (repo / "new.js").write_text("fresh\n")
    cwd = str(repo)

    assert len(_changed(web_git.review_diff(cwd, "guard.js", "uncommitted", None, False))) == 8
    assert _changed(web_git.review_diff(cwd, "guard.js", "uncommitted", None, False, ignore_whitespace=True)) == [
        "-  if (x > 0) {", "+    if (x >= 0) {"]
    assert web_git.review_diff(cwd, "spaces.js", "uncommitted", None, False, ignore_whitespace=True) == ""
    assert "+fresh" in web_git.review_diff(cwd, "new.js", "uncommitted", None, False, ignore_whitespace=True)

    listed = {row["path"]: row for row in web_git.review_list(cwd, "uncommitted", None)["files"]}
    assert (listed["guard.js"]["added"], listed["guard.js"]["removed"]) == (4, 4)
