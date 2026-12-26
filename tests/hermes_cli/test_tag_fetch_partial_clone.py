"""The post-update tag fetch must not convert a full clone into a partial one.

`fetch_full_commit_graph` passes `--filter=tree:0` so installer-created partial
clones keep fetching trees on demand. But `git fetch --filter=...` *writes*
`remote.origin.promisor` / `remote.origin.partialclonefilter` even on a repo
where the user removed them — silently converting a deliberately de-partialised
checkout back into a partial clone and re-arming the `should_include_obj`
fetch failure (#122353). The filter may only be passed when the repo already is
a partial clone. These tests pin the relationship between the repo's promisor
config before the fetch and its config after — not any current git output.
"""

import os
import subprocess
from pathlib import Path

import pytest

from hermes_cli.gitlock import fetch_full_commit_graph


def _server_repo(tmp_path: Path) -> Path:
    root = tmp_path / "server"
    root.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=root, env=env, check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    (root / "tracked").write_text("release\n", encoding="utf-8")
    git("add", "tracked")
    git("commit", "-qm", "release")
    git("tag", "v0.21.5")
    git("commit", "-q", "--allow-empty", "-m", "after release")
    git("tag", "v0.21.6")
    return root


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout.strip()


def _config_values(root: Path, key: str) -> list[str]:
    proc = subprocess.run(["git", "config", "--get-all", key], cwd=root,
                          capture_output=True, text=True, encoding="utf-8", check=False)
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _has_promisor_config(root: Path) -> bool:
    values = _config_values(root, "remote.origin.promisor")
    return any(value.lower() == "true" for value in values)


def _clone(tmp_path: Path, server: Path, name: str, *clone_args: str) -> Path:
    checkout = tmp_path / name
    subprocess.run(["git", "clone", "-q", *clone_args, server.as_uri(), str(checkout)],
                   check=True, capture_output=True)
    return checkout


def test_tag_fetch_never_writes_promisor_config_on_a_full_clone(tmp_path):
    # The #122353 report: a full clone that was deliberately de-partialised
    # (promisor keys removed) must not gain them back from the tag fetch.
    checkout = _clone(tmp_path, _server_repo(tmp_path), "full", "--no-tags")
    assert not _has_promisor_config(checkout)

    fetch_full_commit_graph(checkout)

    assert not _has_promisor_config(checkout)
    assert _config_values(checkout, "remote.origin.partialclonefilter") == []
    # The fetch still did its job: the tags arrived.
    assert "v0.21.6" in _git(checkout, "tag", "--list")


def test_tag_fetch_preserves_a_non_default_partial_clone_filter(tmp_path):
    # A partial clone whose filter the user set themselves (blob:none) must not
    # be silently tightened to tree:0 by the tag fetch — repeat the clone's own
    # filter instead.
    server = _server_repo(tmp_path)
    _git(server, "config", "uploadpack.allowFilter", "true")
    checkout = _clone(tmp_path, server, "blobless", "--no-tags", "--filter=blob:none")
    assert _has_promisor_config(checkout)

    fetch_full_commit_graph(checkout)

    assert _git(checkout, "config", "--get", "remote.origin.partialclonefilter") == "blob:none"
    assert "v0.21.6" in _git(checkout, "tag", "--list")


def test_a_tag_refresh_is_bounded_short_and_a_history_fill_keeps_the_long_budget(tmp_path, monkeypatch):
    # A tags-only refresh on a full-history checkout is a ref listing; a slow remote must not hold
    # the update for 15 minutes when a miss only leaves the version label stale. Filling a shallow
    # checkout's history really transfers commits, so it keeps the long budget.
    from hermes_cli import gitlock

    server = _server_repo(tmp_path)
    _git(server, "config", "uploadpack.allowFilter", "true")
    full = _clone(tmp_path, server, "full", "--no-tags")
    shallow = _clone(tmp_path, server, "shallow", "--depth", "1")
    seen = {}
    real = gitlock.run_git

    def recording(git_cmd, args, **kwargs):
        if args[:1] == ["fetch"]:
            seen[kwargs["cwd"]] = kwargs["timeout"]
        return real(git_cmd, args, **kwargs)

    monkeypatch.setattr(gitlock, "run_git", recording)
    assert fetch_full_commit_graph(full) is False
    assert fetch_full_commit_graph(shallow) is True

    assert seen[str(full)] == gitlock._TAG_REFRESH_TIMEOUT_SECONDS < seen[str(shallow)]
    assert seen[str(shallow)] == gitlock._HISTORY_FETCH_TIMEOUT_SECONDS
    assert "v0.21.6" in _git(full, "tag", "--list")


@pytest.mark.parametrize("prune_key", ["fetch.prune", "remote.origin.prune"])
def test_tag_fetch_never_prunes_upstream_release_tags_under_fetch_prune(tmp_path, prune_key):
    """With fetch.prune=true or remote.origin.prune=true, refreshing refs/tags/v* from a
    lagging fork origin must not delete newer release tags already fetched from upstream.
    (--no-prune-tags is also passed defensively even though fetch.pruneTags=true alone
    does not prune under --no-tags.)"""
    checkout = _clone(tmp_path, _server_repo(tmp_path), "fork")
    _git(checkout, "config", prune_key, "true")
    _git(checkout, "tag", "v0.21.7")

    fetch_full_commit_graph(checkout)

    tags = _git(checkout, "tag", "--list").splitlines()
    assert "v0.21.6" in tags
    assert "v0.21.7" in tags
