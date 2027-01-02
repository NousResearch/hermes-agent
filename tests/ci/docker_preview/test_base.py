"""The release a preview build counts as, and the version its install stamp carries.

Every case builds its own git repository under tmp_path; nothing reads this
checkout's history or the network. The stamped version must equal what the release helper
``scripts.releases.distance.dev_version`` computes on a checkout of the head.
"""
import subprocess

import pytest

from scripts.ci.docker_preview import base
from scripts.releases import distance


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

    with pytest.raises(base.NoReleaseTag):
        base.base_release(tmp_path, head)
    with pytest.raises(base.NoReleaseTag):
        base.dev_version_at(tmp_path, head)


def test_dev_version_at_a_release_commit_is_exactly_the_release(repo):
    git(repo["path"], "tag", "v0.23.5", repo["head"])

    assert base.dev_version_at(repo["path"], repo["head"]) == "0.23.5"


def test_base_reads_origin_main_unless_told_otherwise(repo):
    git(repo["path"], "checkout", "--quiet", "pr")
    git(repo["path"], "branch", "--quiet", "-D", "main")

    assert base.base_release(repo["path"], repo["head"]) == "0.23.3"
    assert base.base_release(repo["path"], repo["head"], main_ref="v0.23.2") == "0.23.2"



def checkout_at(repo, head, tmp_path):
    clone = tmp_path / f"clone-{head[:7]}"
    git(repo, "clone", "--quiet", str(repo), str(clone))
    git(clone, "checkout", "--quiet", "--detach", head)
    return clone


@pytest.mark.parametrize("case", ["pr-head", "pr-only-tag", "release-commit", "main"])
def test_dev_version_at_equals_the_release_helper_on_a_checkout_of_the_head(repo, tmp_path_factory, case):
    path = repo["path"]
    head = repo["head"]
    if case == "pr-only-tag":
        git(path, "tag", "v9.9.9", repo["first"])
    elif case == "release-commit":
        git(path, "tag", "v0.23.5", head)
    elif case == "main":
        head = git(path, "rev-parse", "main")

    expected = distance.dev_version(checkout_at(path, head, tmp_path_factory.mktemp("parity")))

    assert base.dev_version_at(path, head) == expected
    assert base.distance_at(path, head) == (0 if "+" not in expected else int(expected.split("+")[1].split(".")[0]))


def test_distance_and_commit_date_at_the_head(repo):
    path = repo["path"]

    assert base.distance_at(path, repo["head"]) == 2
    assert base.distance_at(path, repo["first"]) == 1
    assert base.commit_date(path, repo["head"]) == int(git(path, "log", "-1", "--format=%ct", repo["head"]))
    assert base.highest_release(path, repo["first"]) == "0.23.3"
    assert base.highest_release(path, "main") == "0.24.0"


def test_a_bare_treeless_copy_answers_the_same(repo, tmp_path):
    """The plan job reads a bare repository fetched without trees, never a checkout."""
    bare = tmp_path / "meta.git"
    git(repo["path"], "config", "uploadpack.allowFilter", "true")
    git(repo["path"], "clone", "--quiet", "--bare", "--no-local", "--filter=tree:0", str(repo["path"]), str(bare))

    assert base.base_release(bare, repo["head"], "main") == "0.23.3"
    assert base.dev_version_at(bare, repo["head"]) == f"0.23.3+2.g{short(repo['path'], repo['head'])}"
    assert base.distance_at(bare, repo["head"]) == 2
    assert base.commit_date(bare, repo["head"]) == base.commit_date(repo["path"], repo["head"])
