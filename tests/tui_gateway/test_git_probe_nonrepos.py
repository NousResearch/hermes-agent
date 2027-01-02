"""A non-repo session list should not start a git process for each distinct cwd."""
import os
import subprocess
from pathlib import Path

import pytest

from tui_gateway import git_probe


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def probe(argv, **_kwargs):
        seen.append(argv)
        return "delegated"

    git_probe.invalidate()
    monkeypatch.setattr(git_probe, "bounded_git_probe", probe)
    yield seen
    git_probe.invalidate()


def _hide_ancestor_markers(monkeypatch, root):
    """Model a host where no ancestor of ``root`` carries a git marker.

    CI checkouts place the pytest temp directory inside a repository, where the
    real ancestor walk legitimately sees the checkout's ``.git``. Mask only
    marker probes strictly above the test root so the non-repo fast path and
    local-marker checks stay deterministic in both layouts.
    """
    physical_root = Path(root).resolve(strict=True)
    ancestors = set(physical_root.parents)
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):
        candidate = Path(path)
        if candidate.name in {".git", "HEAD"} and candidate.parent in ancestors:
            raise FileNotFoundError(path)
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)


def _git(*args):
    subprocess.run(["git", *args], check=True, text=True, capture_output=True)


@pytest.mark.platforms("posix")
def test_many_negative_session_roots_are_probe_free_integration(tmp_path, calls):
    """Real filesystem ancestors; skips when tmp_path belongs to a checkout."""
    if any((p / ".git").exists() or (p / "HEAD").exists() for p in tmp_path.parents):
        pytest.skip("the test temp directory belongs to a checkout")
    paths = [tmp_path / str(i) for i in range(32)]
    for p in paths:
        p.mkdir()
    git_probe.warm_roots(str(p) for p in paths)
    assert calls == []
    assert all(git_probe.resolve(str(p)) is None for p in paths)
    (tmp_path / ".git").mkdir()
    git_probe.invalidate()
    assert git_probe.repo_root(str(paths[0])) == "delegated"
    assert len(calls) == 1


@pytest.mark.platforms("posix")
def test_many_negative_session_roots_are_probe_free_even_inside_checkout(tmp_path, calls, monkeypatch):
    paths = [tmp_path / str(i) for i in range(32)]
    for p in paths:
        p.mkdir()
    _hide_ancestor_markers(monkeypatch, tmp_path)
    git_probe.warm_roots(str(p) for p in paths)
    assert calls == []
    assert all(git_probe.resolve(str(p)) is None for p in paths)
    (tmp_path / ".git").mkdir()
    git_probe.invalidate()
    assert git_probe.repo_root(str(paths[0])) == "delegated"
    assert len(calls) == 1


@pytest.mark.parametrize("marker", [".git", "HEAD", ".git-file"])
def test_nested_checkout_and_worktree_and_bare_are_delegated(tmp_path, calls, monkeypatch, marker):
    _hide_ancestor_markers(monkeypatch, tmp_path)
    if marker == ".git":
        (tmp_path / ".git").mkdir()
    else:
        (tmp_path / marker.replace("-file", "")).write_text("placeholder")
    child = tmp_path / "nested/dir"
    child.mkdir(parents=True)
    assert git_probe.repo_root(str(child)) == "delegated"
    assert calls[0][-2:] == ["rev-parse", "--show-toplevel"]


@pytest.mark.platforms("posix")
def test_lookup_uses_physical_ancestors(tmp_path, calls, monkeypatch):
    _hide_ancestor_markers(monkeypatch, tmp_path)
    checkout = tmp_path / "repo"
    (checkout / ".git").mkdir(parents=True)
    (checkout / "sub").mkdir()
    link = tmp_path / "linked"
    link.symlink_to(checkout / "sub", target_is_directory=True)
    assert git_probe.repo_root(str(link)) == "delegated"
    assert len(calls) == 1


def test_non_discovery_commands_still_reach_git(tmp_path, calls):
    assert git_probe.run_git(str(tmp_path), "status") == "delegated"
    assert len(calls) == 1


@pytest.mark.platforms("posix")
def test_uncertain_lookup_defers_to_git(tmp_path, calls, monkeypatch):
    original = os.lstat

    def stat(path, *args, **kwargs):
        if Path(path).name == ".git":
            raise PermissionError
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", stat)
    assert git_probe.repo_root(str(tmp_path)) == "delegated"
    assert len(calls) == 1


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("refresh", ["invalidate", "expiry"])
def test_real_git_init_after_negative_is_delegated(tmp_path, calls, monkeypatch, refresh):
    _hide_ancestor_markers(monkeypatch, tmp_path)
    if refresh == "expiry":
        monkeypatch.setattr(git_probe, "_NEG_TTL", 0)
    work = tmp_path / "work"
    work.mkdir()
    assert git_probe.repo_root(str(work)) == ""
    assert calls == []
    _git("init", "-q", "-b", "main", str(work))
    if refresh == "invalidate":
        git_probe.invalidate()
    assert git_probe.repo_root(str(work)) == "delegated"
    assert len(calls) == 1


@pytest.mark.platforms("posix")
def test_real_worktree_and_bare_layouts_are_delegated(tmp_path, calls, monkeypatch):
    _hide_ancestor_markers(monkeypatch, tmp_path)
    repo = tmp_path / "repo"
    _git("init", "-q", "-b", "main", str(repo))
    _git("-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
         "commit", "--allow-empty", "-qm", "init")
    worktree = tmp_path / "worktree"
    _git("-C", str(repo), "worktree", "add", "-q", "-b", "wt", str(worktree))
    assert (worktree / ".git").is_file()
    assert git_probe.repo_root(str(worktree)) == "delegated"
    bare = tmp_path / "bare.git"
    _git("init", "-q", "--bare", str(bare))
    assert (bare / "HEAD").is_file()
    git_probe.invalidate()
    assert git_probe.repo_root(str(bare)) == "delegated"
    bare_worktree = tmp_path / "bare_with_worktree.git"
    _git("init", "-q", "--bare", str(bare_worktree))
    _git("--git-dir", str(bare_worktree), "config", "core.worktree", str(repo))
    _git("--git-dir", str(bare_worktree), "config", "core.bare", "false")
    git_probe.invalidate()
    assert git_probe.repo_root(str(bare_worktree)) == "delegated"
    assert len(calls) == 3


@pytest.mark.platforms("posix")
def test_real_repo_symlink_and_outside_symlink(tmp_path, calls, monkeypatch):
    _hide_ancestor_markers(monkeypatch, tmp_path)
    repo = tmp_path / "repo"
    _git("init", "-q", "-b", "main", str(repo))
    (repo / "sub").mkdir()
    into_repo = tmp_path / "into_repo"
    into_repo.symlink_to(repo / "sub", target_is_directory=True)
    assert git_probe.repo_root(str(into_repo)) == "delegated"
    assert len(calls) == 1
    outside = tmp_path / "outside"
    outside.mkdir()
    link_outside = tmp_path / "link_outside"
    link_outside.symlink_to(outside, target_is_directory=True)
    assert git_probe.repo_root(str(link_outside)) == ""
    assert len(calls) == 1


@pytest.mark.platforms("posix")
@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="requires unprivileged POSIX permissions")
def test_real_unreadable_directory_defers_to_git(tmp_path, calls, monkeypatch):
    _hide_ancestor_markers(monkeypatch, tmp_path)
    repo = tmp_path / "repo"
    _git("init", "-q", "-b", "main", str(repo))
    locked = repo / "locked"
    locked.mkdir()
    locked.chmod(0o400)
    try:
        assert git_probe.repo_root(str(locked)) == "delegated"
        assert len(calls) == 1
    finally:
        locked.chmod(0o700)


@pytest.mark.platforms("posix")
def test_ambiguous_markers_defer_to_git(tmp_path, calls, monkeypatch):
    _hide_ancestor_markers(monkeypatch, tmp_path)
    bad_file = tmp_path / "bad_file"
    bad_file.mkdir()
    (bad_file / ".git").write_text("not a gitdir\n")
    assert git_probe.repo_root(str(bad_file)) == "delegated"
    assert len(calls) == 1
    empty_git_dir = tmp_path / "empty_git_dir"
    (empty_git_dir / ".git").mkdir(parents=True)
    git_probe.invalidate()
    assert git_probe.repo_root(str(empty_git_dir)) == "delegated"
    assert len(calls) == 2
