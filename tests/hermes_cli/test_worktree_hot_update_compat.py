"""Regression tests for worktree archive/sweep/ops under an older cached _subprocess_compat."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

import hermes_cli
import hermes_cli._subprocess_compat as real_compat


def _make_legacy_v1_0_0_compat() -> ModuleType:
    """Shape of ``hermes_cli._subprocess_compat`` in v1.0.0: all prior helpers, no ``WorkspaceGit``/``workspace_git``."""
    fake = ModuleType("hermes_cli._subprocess_compat")
    for name, val in vars(real_compat).items():
        if name not in ("WorkspaceGit", "workspace_git"):
            setattr(fake, name, val)
    return fake


def _reload_worktree_modules(monkeypatch: pytest.MonkeyPatch, fake_compat: ModuleType):
    monkeypatch.setitem(sys.modules, "hermes_cli._subprocess_compat", fake_compat)
    monkeypatch.setattr(hermes_cli, "_subprocess_compat", fake_compat)
    for name in (
        "hermes_cli.worktree_archive",
        "hermes_cli.worktree_retention",
        "hermes_cli.worktree_ops",
        "hermes_cli.worktree_sweep",
        "agent.subagents.worktree",
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)
    archive = importlib.import_module("hermes_cli.worktree_archive")
    retention = importlib.import_module("hermes_cli.worktree_retention")
    ops = importlib.import_module("hermes_cli.worktree_ops")
    sweep = importlib.import_module("hermes_cli.worktree_sweep")
    sub_wt = importlib.import_module("agent.subagents.worktree")
    return archive, retention, ops, sweep, sub_wt


def _init_repo_with_worktree(tmp_path: Path) -> tuple[Path, Path, str, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@local", "-c", "user.name=t", "commit", "-q", "-m", "init"],
        cwd=repo, check=True,
    )
    base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    wt = tmp_path / "wt"
    branch = "hermes-subagent/hot-update-test"
    subprocess.run(["git", "worktree", "add", "-q", str(wt), "-b", branch, "HEAD"], cwd=repo, check=True)
    return repo, wt, branch, base_sha


def test_import_and_env_tolerate_pre_workspace_git_tuple_compat(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    fake = _make_legacy_v1_0_0_compat()
    fake.workspace_git = lambda cwd, worktree_add=False: ("/usr/bin/git", {"GIT_CONFIG_COUNT": "0"})
    archive, retention, ops, _sweep, _sub_wt = _reload_worktree_modules(monkeypatch, fake)

    guarded = archive._env(tmp_path)
    assert guarded.git == "/usr/bin/git"
    assert int(guarded.env["GIT_CONFIG_COUNT"]) == len(archive._RAW_CONFIG)
    assert retention._env(tmp_path).env["GIT_OPTIONAL_LOCKS"] == "0"
    assert ops.workspace_git(tmp_path).git == "/usr/bin/git"


def test_finalize_and_archive_succeed_under_v1_0_0_cached_compat(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    repo, wt, branch, base_sha = _init_repo_with_worktree(tmp_path)
    (wt / "app.py").write_text("x = 2\n", encoding="utf-8")

    _archive, _retention, _ops, _sweep, sub_wt = _reload_worktree_modules(
        monkeypatch, _make_legacy_v1_0_0_compat()
    )
    payload = sub_wt.finalize_subagent_worktree(
        {"path": str(wt), "branch": branch, "repo_root": str(repo), "base_commit": base_sha},
        prune=True,
    )
    assert payload.get("dirty") is True
    assert str(payload.get("archive", "")).startswith("refs/hermes/archive/")
    assert payload.get("pruned") is True
    assert not wt.exists()


def test_clean_worktree_prune_succeeds_under_v1_0_0_cached_compat(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    repo, wt, branch, base_sha = _init_repo_with_worktree(tmp_path)

    _archive, _retention, _ops, _sweep, sub_wt = _reload_worktree_modules(
        monkeypatch, _make_legacy_v1_0_0_compat()
    )
    payload = sub_wt.finalize_subagent_worktree(
        {"path": str(wt), "branch": branch, "repo_root": str(repo), "base_commit": base_sha},
        prune=True,
    )
    assert payload.get("pruned") is True
    assert not wt.exists()
