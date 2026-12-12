"""Source checkout version evidence for bundled migration (pyproject declares the 0.0.0 placeholder)."""

from __future__ import annotations

from pathlib import Path
import shutil

import pytest

from hermes_cli import boot_bootstrap
from hermes_cli.bundle_migration import assess_downgrade_risk, inspect_git_state, read_checkout_version
from hermes_cli.bundle_migration import git_safety
from tests.hermes_cli.bundle_migration_test_support import _git

_GIT = shutil.which("git")
pytestmark = pytest.mark.skipif(_GIT is None, reason="needs git")


def _placeholder_checkout(repo: Path) -> str:
    """A release-shaped source tree: pyproject says 0.0.0, ``__version__`` is lazy (no literal)."""
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "hermes_cli").mkdir(exist_ok=True)
    (repo / "hermes_cli" / "__init__.py").write_text("__version__: str\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text('[project]\nname = "hermes-agent"\nversion = "0.0.0"\n', encoding="utf-8")
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "release")
    return _git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("annotated", [True, False])
def test_release_tag_at_detached_head_is_the_version(tmp_path: Path, packed: bool, annotated: bool) -> None:
    repo = tmp_path / "hermes-agent"
    _placeholder_checkout(repo)
    _git(repo, *(["tag", "-a", "v1.0.0", "-m", "v1.0.0"] if annotated else ["tag", "v1.0.0"]))
    if packed:
        _git(repo, "pack-refs", "--all")
    _git(repo, "checkout", "--detach", "v1.0.0")

    assert read_checkout_version(repo, git_cmd=_GIT) == "1.0.0"


def test_highest_stable_tag_wins_and_other_tags_are_ignored(tmp_path: Path) -> None:
    repo = tmp_path / "hermes-agent"
    _placeholder_checkout(repo)
    for tag in ("v1.0.2", "v1.0.10", "v1.1.0-rc.1", "v0.0.0", "1.9.9", "canary.20261120T064609Z-v2.0.0"):
        _git(repo, "tag", tag)

    assert read_checkout_version(repo, git_cmd=_GIT) == "1.0.10"


@pytest.mark.parametrize("tags", [(), ("v0.0.0",), ("v1.1.0-rc.1", "v2026.7.20", "1.0.0")])
def test_no_stable_tag_at_head_is_unknown_not_placeholder(tmp_path: Path, tags: tuple[str, ...]) -> None:
    repo = tmp_path / "hermes-agent"
    _placeholder_checkout(repo)
    for tag in tags:
        _git(repo, "tag", tag)

    assert read_checkout_version(repo, git_cmd=_GIT) is None


def test_head_past_release_tag_is_unknown(tmp_path: Path) -> None:
    repo = tmp_path / "hermes-agent"
    _placeholder_checkout(repo)
    _git(repo, "tag", "-a", "v1.0.0", "-m", "v1.0.0")
    _git(repo, "commit", "--allow-empty", "-m", "later")

    assert read_checkout_version(repo, git_cmd=_GIT) is None


def test_linked_worktree_gitfile_reads_its_own_head(tmp_path: Path) -> None:
    main = tmp_path / "main"
    _placeholder_checkout(main)
    _git(main, "tag", "-a", "v1.0.3", "-m", "v1.0.3")
    _git(main, "commit", "--allow-empty", "-m", "later")
    worktree = tmp_path / "hermes-agent"
    _git(main, "worktree", "add", "--detach", str(worktree), "v1.0.3")

    assert (worktree / ".git").is_file()
    assert read_checkout_version(worktree, git_cmd=_GIT) == "1.0.3"
    assert read_checkout_version(main, git_cmd=_GIT) is None


@pytest.mark.parametrize("broken", ["no_git_entry", "empty_git_dir", "dangling_gitfile"])
def test_enclosing_repository_is_never_consulted(tmp_path: Path, broken: str) -> None:
    outer = tmp_path / "outer"
    _placeholder_checkout(outer)
    _git(outer, "tag", "v9.9.9")
    inner = outer / "hermes-agent"
    inner.mkdir()
    (inner / "pyproject.toml").write_text('[project]\nversion = "0.0.0"\n', encoding="utf-8")
    if broken == "empty_git_dir":
        (inner / ".git").mkdir()
    elif broken == "dangling_gitfile":
        (inner / ".git").write_text("gitdir: ../elsewhere/.git/worktrees/x\n", encoding="utf-8")

    assert read_checkout_version(inner, git_cmd=_GIT) is None


def test_no_git_entry_does_not_look_up_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _refuse() -> str:
        raise AssertionError("no .git: git must not be resolved")

    monkeypatch.setattr(boot_bootstrap, "_git_binary", _refuse)
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "0.0.0"\n', encoding="utf-8")

    assert read_checkout_version(tmp_path) is None


def test_concrete_historical_versions_win_without_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "hermes-agent"
    _placeholder_checkout(repo)
    _git(repo, "tag", "v1.0.0")

    def _refuse(*_a, **_k):
        raise AssertionError("a concrete declared version needs no git")

    monkeypatch.setattr(git_safety, "_run_git", _refuse)
    (repo / "pyproject.toml").write_text('[project]\nname = "hermes-agent"\nversion = "0.19.0"\n', encoding="utf-8")
    assert read_checkout_version(repo) == "0.19.0"

    (repo / "pyproject.toml").write_text('[project]\nname = "hermes-agent"\nversion = "0.0.0"\n', encoding="utf-8")
    (repo / "hermes_cli" / "__init__.py").write_text('__version__ = "0.18.2"\n', encoding="utf-8")
    assert read_checkout_version(repo) == "0.18.2"


def test_no_usable_git_is_unknown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "hermes-agent"
    _placeholder_checkout(repo)
    _git(repo, "tag", "v1.0.0")
    monkeypatch.setattr(boot_bootstrap, "_git_binary", lambda: None)

    assert read_checkout_version(repo) is None
    assert read_checkout_version(repo, git_cmd=str(tmp_path / "missing-git")) is None


def test_explicit_git_cmd_is_used_and_pm_lookup_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "hermes-agent"
    _placeholder_checkout(repo)
    _git(repo, "tag", "v1.0.4")

    def _refuse() -> str:
        raise AssertionError("explicit git_cmd must be honored")

    monkeypatch.setattr(boot_bootstrap, "_git_binary", _refuse)
    assert read_checkout_version(repo, git_cmd=_GIT) == "1.0.4"


def test_pm_managed_git_reports_version_when_path_git_is_unresolvable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The measured Windows case: PATH git missing, pm git installed, detached at v1.0.0, pyproject 0.0.0."""
    hermes_home = tmp_path / "home"
    repo = hermes_home / "hermes-agent"
    _placeholder_checkout(repo)
    _git(repo, "remote", "add", "origin", "https://github.com/NousResearch/hermes-agent.git")
    _git(repo, "tag", "-a", "v1.0.0", "-m", "v1.0.0")
    _git(repo, "checkout", "--detach", "v1.0.0")
    monkeypatch.setattr(git_safety, "resolve_usable_git", lambda *a, **k: None)
    monkeypatch.setattr(boot_bootstrap, "_git_binary", lambda: _GIT)

    state = inspect_git_state(repo, hermes_home=hermes_home)

    assert state.version == "1.0.0"
    assert state.safe_to_delete is False
    assert "git_inspection_failed" in state.keep_reasons


@pytest.mark.parametrize(("bundle_version", "newer"), [("1.0.3", True), ("1.0.5", False)])
def test_tag_version_feeds_downgrade_guard(tmp_path: Path, bundle_version: str, newer: bool) -> None:
    hermes_home = tmp_path / "home"
    repo = hermes_home / "hermes-agent"
    _placeholder_checkout(repo)
    _git(repo, "remote", "add", "origin", "https://github.com/NousResearch/hermes-agent.git")
    _git(repo, "tag", "-a", "v1.0.5", "-m", "v1.0.5")
    _git(repo, "checkout", "--detach", "v1.0.5")
    state = inspect_git_state(repo, hermes_home=hermes_home, git_cmd=_GIT)

    risk = assess_downgrade_risk(repo, hermes_home, source_git=state, bundle_version=bundle_version)

    assert risk.source_version == "1.0.5"
    assert risk.newer_than_bundle is newer
    assert ("source_version_newer" in risk.reasons) is newer
