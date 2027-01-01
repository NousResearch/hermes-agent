"""Review-pane per-change actions act on exactly one hunk, and refuse a hunk the file no longer holds."""

import subprocess

import pytest

from hermes_cli import web_git


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8",
                          check=True, timeout=10).stdout


def read(path):
    return path.read_text(encoding="utf-8-sig")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "sub").mkdir(parents=True)
    git(root, "init", "-q")
    target = root / "sub" / "f.txt"
    target.write_text("".join(f"{n}\n" for n in range(1, 31)), encoding="utf-8")
    git(root, "add", ".")
    git(root, "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-qm", "init")
    target.write_text(read(target).replace("3\n", "three\n", 1).replace("25\n", "twentyfive\n"), encoding="utf-8")
    return root


def _hunks(cwd):
    diff = web_git.review_diff(cwd, "f.txt", "uncommitted", None, False)
    return ["@@" + h.rstrip("\n") for h in diff.split("\n@@")[1:]]


def test_one_hunk_stages_and_reverts_alone_from_a_subdirectory(repo):
    sub = str(repo / "sub")
    first, second = _hunks(sub)

    web_git.review_hunk(sub, "f.txt", second, "stage")
    assert "+twentyfive" in git(repo, "diff", "--cached") and "three" not in git(repo, "diff", "--cached")

    web_git.review_hunk(sub, "f.txt", first, "revert")
    text = read(repo / "sub" / "f.txt")
    assert "three" not in text and "twentyfive" in text
    assert not list((repo / ".git").glob("hermes-review-hunk-*"))


def test_a_hunk_the_file_no_longer_holds_is_refused_untouched(repo):
    sub = str(repo / "sub")
    first, _ = _hunks(sub)
    target = repo / "sub" / "f.txt"
    target.write_text(read(target).replace("three", "THREE"), encoding="utf-8")
    before = read(target)

    with pytest.raises(RuntimeError, match="no longer matches"):
        web_git.review_hunk(sub, "f.txt", first, "revert")
    assert read(target) == before


def test_a_hunk_keeps_carriage_returns_and_leaves_the_permission_change(repo):
    sub, target = str(repo / "sub"), repo / "sub" / "f.txt"
    target.write_bytes(b"".join(b"%d\r\n" % n for n in range(1, 31)))
    git(repo, "-c", "user.email=t@example.invalid", "-c", "user.name=t", "commit", "-qam", "crlf")
    target.write_bytes(target.read_bytes().replace(b"3\r\n", b"three\r\n", 1).replace(b"25\r\n", b"twentyfive\r\n"))
    target.chmod(0o755)

    web_git.review_hunk(sub, "f.txt", _hunks(sub)[0], "stage")
    assert subprocess.run(["git", "-C", sub, "show", ":./f.txt"], capture_output=True, check=True, timeout=10).stdout.count(b"three\r\n") == 1
    assert "mode" not in git(repo, "diff", "--cached")
    [row] = web_git.review_list(sub, "uncommitted", None)["files"]
    assert row["staged"] and row["unstaged"]


def test_a_file_git_converts_is_left_to_the_whole_file_actions(repo):
    (repo / ".gitattributes").write_text("*.txt filter=crypt\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="whole file"):
        web_git.review_hunk(str(repo / "sub"), "f.txt", "@@ -1 +1 @@", "stage")
