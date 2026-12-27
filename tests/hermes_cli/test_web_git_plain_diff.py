"""Review diffs come back as plain unified text whatever the repository sets for diff output.

A real repository with ``color.ui``/``color.diff = always`` and ``diff.suppressBlankEmpty = true``:
the Review pane parses ``@@`` hunks and ``' '``-marked context lines, so ANSI codes or a missing
blank-line marker leave it with nothing (or the wrong lines) to show.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from hermes_cli import web_git

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git required")


def _git(repo: Path, *args: str) -> None:
    env = {"HOME": str(repo.parent), "PATH": os.environ["PATH"], "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": os.devnull}
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, env=env)


def test_review_diffs_ignore_repo_color_and_blank_line_settings(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.invalid")
    (repo / "a.txt").write_text("a\n\nb\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    for key, value in (("color.ui", "always"), ("color.diff", "always"), ("diff.suppressBlankEmpty", "true")):
        _git(repo, "config", key, value)
    (repo / "a.txt").write_text("A\n\nB\n")

    for diff in (web_git.review_diff(str(repo), "a.txt", "uncommitted", None, False),
                 web_git.file_diff_vs_head(str(repo), "a.txt")):
        assert "\x1b[" not in diff
        assert "@@ -1,3 +1,3 @@\n-a\n+A\n \n-b\n+B\n" in diff
