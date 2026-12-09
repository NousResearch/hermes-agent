"""The release a preview build counts as, and the version its install stamp carries.

Every case builds its own git repository under tmp_path; nothing reads this
checkout's history or the network.
"""
import subprocess

import pytest

from scripts.ci.docker_preview import base
from scripts.releases.distance import NoReleaseTag


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True, encoding="utf-8").strip()


def commit(repo, message):
    git(repo, "commit", "--allow-empty", "--quiet", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def init(repo):
    git(repo, "init", "--initial-branch=main", "--quiet")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.test")
    git(repo, "config", "commit.gpgsign", "false")
    git(repo, "config", "tag.gpgsign", "false")


@pytest.fixture
def repo(tmp_path):
    """main: CalVer v2026.9.24, v0.23.2, v0.23.3 (with the claim rc.1-v0.23.4 on the same
    commit), then v0.24.0 after the PR branched off v0.23.3 with two commits. HEAD is main,
    origin/main points at main."""
    init(tmp_path)
    git(tmp_path, "tag", "v2026.9.24", commit(tmp_path, "calver"))
    git(tmp_path, "tag", "v0.23.2", commit(tmp_path, "0.23.2"))
    branch_point = commit(tmp_path, "0.23.3")
    git(tmp_path, "tag", "v0.23.3", branch_point)
    git(tmp_path, "tag", "rc.1-v0.23.4", branch_point)
    git(tmp_path, "tag", "v0.24.0", commit(tmp_path, "0.24.0"))
    git(tmp_path, "update-ref", "refs/remotes/origin/main", "main")
    git(tmp_path, "checkout", "--quiet", "-b", "pr", branch_point)
    first = commit(tmp_path, "pr one")
    head = commit(tmp_path, "pr two")
    git(tmp_path, "checkout", "--quiet", "main")
    return {"path": tmp_path, "first": first, "head": head}


def short(repo, rev):
    return git(repo, "rev-parse", "--short=7", rev)


def test_base_is_highest_final_release_reachable_from_merge_base(repo):
    assert base.base_release(repo["path"], repo["head"]) == "0.23.3"
    assert base.dev_version_at(repo["path"], repo["head"]) == f"0.23.3+2.g{short(repo['path'], repo['head'])}"


def test_release_tag_on_a_pr_only_commit_is_ignored(repo):
    git(repo["path"], "tag", "v9.9.9", repo["first"])

    assert base.base_release(repo["path"], repo["head"]) == "0.23.3"
    # The install stamp counts from the PR's own tag, so publish can see the two disagree.
    assert base.dev_version_at(repo["path"], repo["head"]) == f"9.9.9+1.g{short(repo['path'], repo['head'])}"


def test_no_reachable_release_fails_loudly(tmp_path):
    init(tmp_path)
    git(tmp_path, "tag", "v2026.9.24", commit(tmp_path, "calver"))
    git(tmp_path, "tag", "rc.1-v0.1.0", commit(tmp_path, "claim"))
    head = commit(tmp_path, "head")
    git(tmp_path, "update-ref", "refs/remotes/origin/main", head)

    with pytest.raises(NoReleaseTag):
        base.base_release(tmp_path, head)
    with pytest.raises(NoReleaseTag):
        base.dev_version_at(tmp_path, head)


def test_dev_version_at_a_release_commit_is_exactly_the_release(repo):
    git(repo["path"], "tag", "v0.23.5", repo["head"])

    assert base.dev_version_at(repo["path"], repo["head"]) == "0.23.5"


def test_base_reads_origin_main_unless_told_otherwise(repo):
    git(repo["path"], "checkout", "--quiet", "pr")
    git(repo["path"], "branch", "--quiet", "-D", "main")

    assert base.base_release(repo["path"], repo["head"]) == "0.23.3"
    assert base.base_release(repo["path"], repo["head"], main_ref="v0.23.2") == "0.23.2"

