"""Source-migration inspection of a partial (``blob:none``) clone never fetches from its remote."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import pytest

from hermes_cli.bundle_migration import assess_downgrade_risk, inspect_git_state
from hermes_cli.bundle_migration import git_safety
from tests.hermes_cli.bundle_migration_test_support import _git

_GIT = shutil.which("git")
pytestmark = pytest.mark.skipif(_GIT is None, reason="needs git")

_GUARD_VARS = ("GIT_NO_LAZY_FETCH", "GIT_ALLOW_PROTOCOL")


def _commit(repo: Path, message: str) -> str:
    _git(repo, "-c", "user.email=test@example.com", "-c", "user.name=Test User", "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _partial_clone_with_remote_only_commit(tmp_path: Path) -> tuple[Path, Path, str]:
    """``(hermes_home, clone, commit)``: a ``blob:none`` clone at ``v1.0.0`` and a commit only its remote has."""
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "--bare", "-b", "main", str(remote))
    _git(remote, "config", "uploadpack.allowFilter", "true")
    _git(remote, "config", "uploadpack.allowAnySHA1InWant", "true")

    seed = tmp_path / "seed"
    _git(tmp_path, "init", "-b", "main", str(seed))
    (seed / "pyproject.toml").write_text('[project]\nname = "hermes-agent"\nversion = "0.0.0"\n', encoding="utf-8")
    _git(seed, "add", ".")
    _commit(seed, "release")
    _git(seed, "tag", "v1.0.0")
    _git(seed, "push", "-q", str(remote), "main", "v1.0.0")

    hermes_home = tmp_path / "home"
    hermes_home.mkdir()
    clone = hermes_home / "hermes-agent"
    _git(tmp_path, "clone", "-q", "--filter=blob:none", remote.as_uri(), str(clone))
    _git(clone, "checkout", "-q", "--detach", "v1.0.0")
    assert _git(clone, "config", "remote.origin.promisor") == "true"

    (seed / "later.txt").write_text("later\n", encoding="utf-8")
    _git(seed, "add", ".")
    remote_only = _commit(seed, "later")
    _git(seed, "push", "-q", str(remote), "main")
    assert not _has_object(clone, remote_only)
    return hermes_home, clone, remote_only


def _has_object(repo: Path, oid: str) -> bool:
    """Whether *repo* has *oid* locally; the probe itself never fetches, on any git version."""
    env = {**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "none"}
    proc = subprocess.run(
        [_GIT, "-C", str(repo), "cat-file", "-e", oid], env=env, capture_output=True, timeout=15, check=False
    )
    return proc.returncode == 0


@pytest.mark.parametrize("guard", ["all", "no_lazy_fetch_only", "allow_protocol_only"])
def test_inspection_of_partial_clone_never_fetches_bundle_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, guard: str
) -> None:
    hermes_home, clone, remote_only = _partial_clone_with_remote_only_commit(tmp_path)
    if guard == "no_lazy_fetch_only":
        # Git 2.45+ (and security releases of some older lines) honour GIT_NO_LAZY_FETCH; others fetch here.
        probe_env = {k: v for k, v in os.environ.items() if k not in _GUARD_VARS}
        probe_env["GIT_NO_LAZY_FETCH"] = "1"
        subprocess.run(
            [_GIT, "-C", str(clone), "cat-file", "-e", remote_only],
            env=probe_env,
            capture_output=True,
            timeout=15,
            check=False,
        )
        if _has_object(clone, remote_only):
            pytest.skip("this git ignores GIT_NO_LAZY_FETCH (added in git 2.45)")
    if guard != "all":
        dropped = "GIT_ALLOW_PROTOCOL" if guard == "no_lazy_fetch_only" else "GIT_NO_LAZY_FETCH"
        full_env = git_safety._offline_git_env
        monkeypatch.setattr(
            git_safety, "_offline_git_env", lambda: {k: v for k, v in full_env().items() if k != dropped}
        )

    state = inspect_git_state(clone, hermes_home=hermes_home, git_cmd=_GIT)
    assert "git_inspection_failed" not in state.keep_reasons
    assert state.version == "1.0.0"
    assert state.commit_date is not None
    risk = assess_downgrade_risk(
        clone,
        hermes_home,
        source_git=state,
        bundle_version="1.0.3",
        bundle_commit=remote_only,
        # Older than HEAD, so the HEAD-is-ancestor-of-bundle check runs too.
        bundle_commit_date=state.commit_date - 1,
        git_cmd=_GIT,
    )

    assert not _has_object(clone, remote_only)
    # Absent locally: not an ancestor of HEAD; HEAD's ancestry to it is unknown, so warn (fail-safe).
    assert "source_commit_ahead" not in risk.reasons
    assert "source_commit_newer" in risk.reasons

    # Control: the same check without the guard lazily fetches the commit from the remote.
    unguarded = {k: v for k, v in os.environ.items() if k not in _GUARD_VARS}
    subprocess.run(
        [_GIT, "-C", str(clone), "merge-base", "--is-ancestor", remote_only, "HEAD"],
        env=unguarded,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert _has_object(clone, remote_only)


def test_offline_git_env_layers_guards_over_inherited_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HERMES_TEST_INHERITED", "kept")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "color.ui")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "never")
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "1")
    monkeypatch.setenv("GIT_NO_LAZY_FETCH", "0")

    env = git_safety._offline_git_env()

    assert env["HERMES_TEST_INHERITED"] == "kept"
    for key in ("PATH", "GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0", "GIT_CONFIG_VALUE_0"):
        assert env[key] == os.environ[key]
    assert env["GIT_NO_LAZY_FETCH"] == "1"
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["GIT_ALLOW_PROTOCOL"] == "none"
