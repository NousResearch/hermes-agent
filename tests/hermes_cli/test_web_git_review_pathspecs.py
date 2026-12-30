"""A review row names one exact file, never a glob.

Git reads a bare pathspec as a pattern, so stage/unstage/discard on a row named
``weird[1].txt`` also hit ``weird1.txt``; discard silently threw away its edits.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from hermes_cli import web_git


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout


def test_glob_looking_row_names_only_touch_that_file(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    target, decoy = tmp_path / "weird[1].txt", tmp_path / "weird1.txt"
    for f in (target, decoy):
        f.write_text("base\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "init")
    target.write_text("base\ntarget edit\n", encoding="utf-8")
    decoy.write_text("base\ndecoy edit\n", encoding="utf-8")

    web_git.review_stage(str(tmp_path), "weird[1].txt")
    assert _git(tmp_path, "diff", "--cached", "--name-only").split() == ["weird[1].txt"]
    _git(tmp_path, "add", "--", "weird1.txt")
    web_git.review_unstage(str(tmp_path), "weird[1].txt")
    assert _git(tmp_path, "diff", "--cached", "--name-only").split() == ["weird1.txt"]
    web_git.review_revert(str(tmp_path), "weird[1].txt")
    (tmp_path / "new[1].txt").write_text("x\n", encoding="utf-8")
    (tmp_path / "new1.txt").write_text("y\n", encoding="utf-8")
    web_git.review_revert(str(tmp_path), "new[1].txt")

    assert target.read_text(encoding="utf-8") == "base\n"
    assert decoy.read_text(encoding="utf-8") == "base\ndecoy edit\n"
    assert not (tmp_path / "new[1].txt").exists()
    assert (tmp_path / "new1.txt").exists()


def test_unstage_covers_both_names_of_a_rename_and_a_repository_without_commits(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "old.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    _git(repo, "add", "-A")
    web_git.review_unstage(str(repo), None)
    assert _git(repo, "status", "--porcelain") == "?? old.txt\n"

    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    _git(repo, "mv", "old.txt", "sub/new.txt")
    web_git.review_unstage(str(repo / "sub"), "sub/new.txt")
    assert _git(repo, "diff", "--cached", "--name-status") == ""

    # The old name is a folder now: what else is staged in it stays staged.
    _git(repo, "reset", "-q", "--hard")
    (repo / "sub" / "new.txt").unlink()
    _git(repo, "mv", "old.txt", "moving")
    (repo / "old.txt").mkdir()
    _git(repo, "mv", "moving", "old.txt/main")
    (repo / "old.txt" / "helper").write_text("unrelated\n", encoding="utf-8")
    _git(repo, "add", "old.txt/helper")
    web_git.review_unstage(str(repo), "old.txt/main")
    assert "old.txt/helper" in _git(repo, "diff", "--cached", "--name-only").split()
