"""``git add -A`` in a Hermes worktree never commits the directory links Hermes put there."""
import subprocess
from pathlib import Path

import pytest

from hermes_cli.worktree_ops import _copy_worktree_includes


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, encoding="utf-8").stdout


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("rules_in", [".gitignore", ".git/info/exclude"])
def test_included_directory_link_is_not_staged(tmp_path: Path, rules_in: str) -> None:
    repo, tree = tmp_path / "repo", tmp_path / "tree"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / rules_in).parent.mkdir(exist_ok=True)
    (repo / rules_in).write_text("node_modules/\nmy libs/", encoding="utf-8")
    (repo / ".worktreeinclude").write_text("node_modules/\nmy libs\nshared\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    for name in ("node_modules", "my libs", "shared"):
        (repo / name).mkdir()
        (repo / name / "dep.js").write_text("x\n", encoding="utf-8")

    for _ in range(2):  # a second worktree adds nothing
        _git(repo, "worktree", "add", "-q", "--detach", str(tree))
        _copy_worktree_includes(str(repo), tree)
        (tree / "feature.py").write_text("x = 1\n", encoding="utf-8")
        _git(tree, "add", "-A")
        assert (tree / "node_modules" / "dep.js").exists()
        # ``shared`` is not ignored in the main checkout, so it stays the user's to see.
        assert _git(tree, "diff", "--cached", "--name-only").split() == ["feature.py", "shared"]
        _git(repo, "worktree", "remove", "--force", str(tree))
    assert (repo / ".git/info/exclude").read_text(encoding="utf-8").count("/node_modules\n") == 1
    assert _git(repo, "status", "--porcelain") == "?? shared/\n"  # real directories read as before


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("excludes", ["../global", "{tmp}/global"])
def test_users_own_exclude_rules_still_win(tmp_path: Path, excludes: str) -> None:
    excludes = excludes.format(tmp=tmp_path)
    repo, tree, other = tmp_path / "repo", tmp_path / "tree", tmp_path / "other"
    repo.mkdir()
    _git(repo, "init", "-q")
    for key, value in (("user.email", "t@example.com"), ("user.name", "Test"),
                       ("core.excludesFile", excludes)):
        _git(repo, "config", key, value)
    (tmp_path / "global").write_text("node_modules/\ndata/\n", encoding="utf-8")
    (repo / ".git/info/exclude").write_text("!data/\n", encoding="utf-8")  # the user wants to see this one
    (repo / ".worktreeinclude").write_text("node_modules\ndata\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    _git(repo, "worktree", "add", "-q", "--detach", str(other))
    (repo / ".gitignore").write_text("node_modules/\n", encoding="utf-8")
    for root in (repo, other):
        for name in ("node_modules", "data"):
            (root / name).mkdir()
            (root / name / "file.txt").write_text("x\n", encoding="utf-8")
    before = [_git(root, "status", "--porcelain") for root in (repo, other)]

    _git(repo, "worktree", "add", "-q", "--detach", str(tree))
    _copy_worktree_includes(str(repo), tree)

    assert [_git(root, "status", "--porcelain") for root in (repo, other)] == before
    assert "?? data/" in before[1] and "node_modules" not in before[1]
    assert _git(tree, "status", "--porcelain") == "?? data\n"
