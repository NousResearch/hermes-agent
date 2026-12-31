"""The review pane's branch scope compares with the base branch of the branch's own pull request."""

import os
import subprocess

import pytest

from hermes_cli import web_git

_FAKE_GH = """#!/bin/sh
[ "$1 $2" = "auth status" ] && exit 0
[ "$1 $2" = "pr view" ] || exit 1
[ -f "$0.switch" ] && git checkout -q other
echo '{"url": "https://example.com/pr/7", "state": "OPEN", "number": 7, "baseRefName": "release"}'
"""


@pytest.mark.platforms("posix")  # the stand-in gh is a shell script
def test_branch_scope_compares_with_the_pull_requests_base(tmp_path, monkeypatch):
    gh = tmp_path / "bin" / "gh"
    gh.parent.mkdir()
    gh.write_text(_FAKE_GH, encoding="utf-8")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{gh.parent}{os.pathsep}{os.environ['PATH']}")
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True)

    def commit(name):
        (repo / name).write_text(f"{name}\n", encoding="utf-8")
        git("add", "-A")
        git("commit", "-qm", name)

    git("init", "-q", "-b", "main")
    commit("base.txt")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    git("checkout", "-qb", "release")
    commit("release.txt")
    git("update-ref", "refs/remotes/origin/release", "HEAD")
    git("checkout", "-qb", "feature")
    commit("feature.txt")
    cwd = str(repo)

    def files(base):
        return [f["path"] for f in web_git.review_list(cwd, "branch", base)["files"]]

    compare = web_git.review_ship_info(cwd)["pr"]["compare"]
    assert files(compare) == ["feature.txt"]
    assert "+feature.txt" in web_git.review_diff(cwd, "feature.txt", "branch", compare, False)
    assert web_git.review_diff(cwd, "release.txt", "branch", compare, False) == ""

    # No pull request, or its base branch was never fetched: the default branch.
    assert files(None) == files("unfetched...feature") == ["feature.txt", "release.txt"]
    # Another branch was checked out since: that branch's pull request says nothing about this one.
    git("checkout", "-qb", "other")
    assert files(compare) == ["feature.txt", "release.txt"]
    # The same when the checkout moves while gh is still answering.
    git("checkout", "-q", "feature")
    (gh.parent / "gh.switch").touch()
    assert files(web_git.review_ship_info(cwd)["pr"]["compare"]) == ["feature.txt", "release.txt"]
