"""Review context reads: bounded unchanged lines of the displayed blob, stale and binary refusal."""

import subprocess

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
    # Branch scope reads HEAD, not the edited worktree.
    assert web_git.review_context(cwd, "f.py", "branch", None, False, 5, 1, None)["lines"] == ["line5"]


def test_binary_blob_gets_no_lines(tmp_path):
    cwd = _repo(tmp_path)
    for scope in ("uncommitted", "branch"):
        result = web_git.review_context(cwd, "b.bin", scope, None, False, 1, 10, None)
        assert result["binary"] and result["lines"] == []
