"""Review context reads: bounded unchanged lines of the displayed blob, stale and binary refusal."""

import hashlib
import os
import subprocess

import pytest

from hermes_cli import web_git


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8")


def _repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "f.py").write_text("".join(f"line{n}\n" for n in range(1, 41)), encoding="utf-8")
    (tmp_path / "b.bin").write_bytes(b"\x00\x01binary")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "init")
    return str(tmp_path)


def test_reveals_bounded_lines_and_refuses_a_changed_blob(tmp_path):
    cwd = _repo(tmp_path)
    (tmp_path / "f.py").write_text("".join(f"line{n}\n" for n in range(1, 41)).replace("line5\n", "LINE5\n"), encoding="utf-8")
    first = web_git.review_context(cwd, "f.py", "uncommitted", None, False, 17, 10, None)
    assert first["lines"] == [f"line{n}" for n in range(17, 27)]
    assert first["total"] == 40 and not first["stale"]
    assert len(web_git.review_context(cwd, "f.py", "uncommitted", None, False, 1, 10_000, None)["lines"]) == 40
    # The diff header's abbreviated id still matches; after another edit it no longer does.
    assert not web_git.review_context(cwd, "f.py", "uncommitted", None, False, 1, 1, first["hash"][:7])["stale"]
    (tmp_path / "f.py").write_text("changed\n", encoding="utf-8")
    stale = web_git.review_context(cwd, "f.py", "uncommitted", None, False, 1, 10, first["hash"][:7])
    assert stale["stale"] and stale["lines"] == []
    for scope, staged in (("uncommitted", False), ("uncommitted", True), ("branch", False)):
        missing = web_git.review_context(cwd, "missing", scope, None, staged, 1, 10, first["hash"])
        assert missing["stale"] and not missing["lines"]
    # Branch scope reads HEAD, not the edited worktree.
    assert web_git.review_context(cwd, "f.py", "branch", None, False, 5, 1, None)["lines"] == ["line5"]


def test_binary_blob_gets_no_lines(tmp_path):
    cwd = _repo(tmp_path)
    for scope in ("uncommitted", "branch"):
        result = web_git.review_context(cwd, "b.bin", scope, None, False, 1, 10, None)
        assert result["binary"] and result["lines"] == []


def _new_side(cwd, *args):
    out = subprocess.run(["git", "diff", *args], cwd=cwd, check=True, capture_output=True).stdout.decode()
    return next(line for line in out.splitlines() if line.startswith("index ")).split("..")[1].split()[0]


def _blob(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def test_lines_and_hash_come_from_the_blob_the_diff_shows_including_crlf(tmp_path):
    cwd = _repo(tmp_path)
    (tmp_path / "crlf.txt").write_bytes(b"a\r\nb\r\nc\r\n")
    _git(tmp_path, "add", "crlf.txt")
    _git(tmp_path, "commit", "-qm", "crlf", "--no-verify")
    (tmp_path / "crlf.txt").write_bytes(b"a\r\nB\r\nc\r\n")
    _git(tmp_path, "add", "crlf.txt")
    # Staged and branch rows show the blob's carriage returns, so context keeps them.
    for scope, staged, args in (("uncommitted", True, ["--cached"]), ("branch", False, ["HEAD~1", "HEAD"])):
        result = web_git.review_context(cwd, "crlf.txt", scope, None, staged, 1, 5, _new_side(cwd, *args))
        assert not result["stale"] and result["lines"][0] == "a\r"
    # autocrlf: the worktree diff shows CRLF content as LF; the returned hash names those bytes.
    _git(tmp_path, "config", "core.autocrlf", "true")
    (tmp_path / "f.py").write_bytes(b"line1\r\nLINE2\r\n")
    result = web_git.review_context(cwd, "f.py", "uncommitted", None, False, 1, 5, _new_side(cwd, "f.py"))
    assert not result["stale"] and result["lines"] == ["line1", "LINE2"]
    assert result["hash"] == _blob(b"line1\nLINE2\n")
    # Index already holds CRLF: git keeps it raw, and so does context.
    (tmp_path / "crlf.txt").write_bytes(b"a\r\nC\r\nc\r\n")
    result = web_git.review_context(cwd, "crlf.txt", "uncommitted", None, False, 1, 5, _new_side(cwd, "crlf.txt"))
    assert not result["stale"] and result["lines"] == ["a\r", "C\r", "c\r"]
    assert result["hash"] == _blob(b"a\r\nC\r\nc\r\n")


@pytest.mark.platforms("posix")  # FIFOs and unprivileged symlinks
def test_worktree_reads_only_bounded_regular_files_inside_the_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    cwd = _repo(repo)
    (tmp_path / "secret.txt").write_text("SECRET\n", encoding="utf-8")
    os.symlink(tmp_path / "secret.txt", repo / "link")
    os.symlink(tmp_path, repo / "outside")
    os.mkfifo(repo / "pipe")
    for path in ("link", "outside/secret.txt", "../secret.txt", str(tmp_path / "secret.txt"), "pipe", ".", ".git/config"):
        for scope in ("uncommitted", "branch"):
            result = web_git.review_context(cwd, path, scope, None, False, 1, 5, None)
            assert result["lines"] == [] and result["hash"] == "", (path, scope)
    # Oversize working-tree files are refused before any hashing; committed blobs by size.
    monkeypatch.setattr(web_git, "_CONTEXT_MAX_BYTES", 64)
    big = web_git.review_context(cwd, "f.py", "uncommitted", None, False, 1, 5, None)
    assert big["tooLarge"] and big["hash"] == "" and big["lines"] == []
    assert web_git.review_context(cwd, "f.py", "branch", None, False, 1, 5, None)["tooLarge"]
