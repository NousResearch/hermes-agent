"""Discard in the review pane really discards rows that are already staged."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from hermes_cli import web_git


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True, encoding="utf-8").stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    for name in ("old.txt", "other.txt"):
        (tmp_path / name).write_text(f"{name}\nbase\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "init")
    (tmp_path / "other.txt").write_text("unrelated edit\n", encoding="utf-8")
    return tmp_path


def test_discard_one_staged_row_leaves_the_rest_alone(repo: Path) -> None:
    (repo / "new.txt").write_text("new\n", encoding="utf-8")
    _git(repo, "add", "new.txt")
    assert web_git.review_revert(str(repo), "new.txt") == {"ok": True}
    assert not (repo / "new.txt").exists()

    _git(repo, "mv", "old.txt", "renamed.txt")
    assert web_git.review_revert(str(repo), "renamed.txt") == {"ok": True}
    assert _git(repo, "status", "--porcelain") == " M other.txt\n"
    assert (repo / "old.txt").read_text(encoding="utf-8") == "old.txt\nbase\n"


def test_discard_never_touches_another_row(repo: Path) -> None:
    # A new file took the renamed file's old name: it is a row of its own.
    _git(repo, "mv", "old.txt", "renamed.txt")
    (repo / "old.txt").write_text("new implementation\n", encoding="utf-8")
    web_git.review_revert(str(repo), "renamed.txt")
    assert not (repo / "renamed.txt").exists()
    assert (repo / "old.txt").read_text(encoding="utf-8") == "new implementation\n"

    # Rows are named from the top of the repository, also when the open folder is below it.
    (repo / "sub").mkdir()
    for path in (repo / "README.md", repo / "sub" / "README.md"):
        path.write_text("draft\n", encoding="utf-8")
    _git(repo, "add", "-A")
    web_git.review_revert(str(repo / "sub"), "README.md")
    assert not (repo / "README.md").exists()
    assert (repo / "sub" / "README.md").exists()


def test_discard_undoes_a_case_only_rename_on_a_case_insensitive_disk(repo: Path, monkeypatch) -> None:
    _git(repo, "mv", "old.txt", "OLD.txt")
    real = os.lstat
    monkeypatch.setattr(web_git.os, "lstat", lambda path, **kw: real(str(path).replace("old.txt", "OLD.txt"), **kw))
    web_git.review_revert(str(repo), "OLD.txt")
    assert _git(repo, "status", "--porcelain") == " M other.txt\n"
    assert (repo / "old.txt").exists()


def test_discard_reads_bracketed_names_literally(repo: Path) -> None:
    for name in ("[id].txt", "i.txt"):
        (repo / name).write_text("draft\n", encoding="utf-8")
    web_git.review_revert(str(repo), "[id].txt")
    assert not (repo / "[id].txt").exists()
    assert (repo / "i.txt").exists()


def test_discard_that_git_refuses_is_not_reported_as_done(repo: Path) -> None:
    (repo / ".git" / "index.lock").touch()
    with pytest.raises(RuntimeError, match="index.lock"):
        web_git.review_revert(str(repo), "other.txt")
