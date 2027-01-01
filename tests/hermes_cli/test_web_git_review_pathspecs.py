"""A review row names one exact file, never a glob.

Git reads a bare pathspec as a pattern, so stage/unstage/discard on a row named
``weird[1].txt`` also hit ``weird1.txt``; discard silently threw away its edits.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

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


def test_stage_accepts_a_tracked_file_in_an_ignored_folder(tmp_path: Path) -> None:
    """``git add <path>`` exits 1 below an ignored folder even when it staged a file git tracks."""
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    out = tmp_path / "out"
    out.mkdir()
    for name in ("edited.txt", "deleted.txt"):
        (out / name).write_text("base\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("out/\n", encoding="utf-8")
    _git(tmp_path, "add", "-f", "out", ".gitignore")
    _git(tmp_path, "commit", "-qm", "tracked output")
    (out / "edited.txt").write_text("base\nedit\n", encoding="utf-8")
    (out / "deleted.txt").unlink()
    (out / "new.txt").write_text("new\n", encoding="utf-8")

    web_git.review_stage(str(tmp_path), "out/edited.txt")
    web_git.review_stage(str(tmp_path), "out/deleted.txt")
    with pytest.raises(RuntimeError, match="ignored"):
        web_git.review_stage(str(tmp_path), "out/new.txt")

    staged = _git(tmp_path, "diff", "--cached", "--name-only").split()
    assert staged == ["out/deleted.txt", "out/edited.txt"]

    # A file that replaced a tracked folder is staged with the folder's removal, not instead of it.
    (out / "edited.txt").unlink()
    (out / "new.txt").unlink()
    out.rmdir()
    (tmp_path / ".gitignore").unlink()
    out.write_text("now a file\n", encoding="utf-8")
    web_git.review_stage(str(tmp_path), "out")
    assert "out" in _git(tmp_path, "diff", "--cached", "--name-only", "--no-renames").split("\n")
