"""Commit in the review pane never records leftover merge conflict markers."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import web_git


def _git(repo: Path, *args: str, check: bool = True) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=check, capture_output=True, text=True, encoding="utf-8").stdout


def test_commit_refuses_markers_then_finishes_the_merge(tmp_path: Path) -> None:
    file = tmp_path / "f.txt"
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    file.write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "init")
    _git(tmp_path, "switch", "-qc", "theirs")
    file.write_text("theirs\n", encoding="utf-8")
    _git(tmp_path, "commit", "-qam", "theirs")
    _git(tmp_path, "switch", "-q", "main")
    file.write_text("ours\n", encoding="utf-8")
    _git(tmp_path, "commit", "-qam", "ours")
    _git(tmp_path, "merge", "theirs", check=False)
    head = _git(tmp_path, "rev-parse", "HEAD")

    for attempt in (lambda: web_git.review_commit(str(tmp_path), "merge", False),
                    lambda: web_git.review_stage(str(tmp_path), None)):
        with pytest.raises(RuntimeError, match=r"Unresolved merge conflict in f\.txt"):
            attempt()
    assert _git(tmp_path, "rev-parse", "HEAD") == head
    assert _git(tmp_path, "status", "--porcelain").startswith("UU f.txt")

    file.write_text("both\n", encoding="utf-8")
    web_git.review_commit(str(tmp_path), "merge", False)
    assert _git(tmp_path, "show", "HEAD:f.txt") == "both\n"
    assert len(_git(tmp_path, "rev-list", "--parents", "-n", "1", "HEAD").split()) == 3
