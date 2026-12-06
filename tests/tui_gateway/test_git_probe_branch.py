"""``git_probe.branch`` is the branch label on Desktop session create and resume info."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

import hermes_cli._subprocess_compat as compat
from tui_gateway import git_probe

_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def _git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd, env=_ENV, check=True, capture_output=True, text=True,
    ).stdout.strip()


@pytest.fixture(autouse=True)
def _need_git():
    try:
        subprocess.run(["git", "--version"], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not available")


@pytest.fixture
def probes(monkeypatch) -> list[list[str]]:
    """Every git probe spawned, as its subcommand."""
    # A probe that times out on a loaded runner falls back to the short HEAD by design; the
    # counts below are about the finished-probe paths.
    monkeypatch.setattr(git_probe, "_GIT_TIMEOUT", 30.0)
    calls: list[list[str]] = []
    real = compat.bounded_probe_run

    def counting(argv, *args, **kwargs):
        calls.append(list(argv)[3:])
        return real(argv, *args, **kwargs)

    monkeypatch.setattr(compat, "bounded_probe_run", counting)
    return calls


def _previous_label(cwd: str) -> str:
    """The label before this probe: ``--show-current``, else the short HEAD."""
    return git_probe.run_git(cwd, "branch", "--show-current") or git_probe.run_git(
        cwd, "rev-parse", "--short", "HEAD")


def _repo(path: Path, *, commit: bool = True) -> str:
    _git("init", "-q", "-b", "main", str(path))
    if commit:
        (path / "f.txt").write_text("v\n", encoding="utf-8")
        _git("add", "-A", cwd=path)
        _git("commit", "-qm", "c", cwd=path)
    return str(path)


def test_outside_a_repository_one_spawn_answers_empty(tmp_path, probes):
    assert git_probe.branch(str(tmp_path)) == ""
    assert len(probes) == 1, probes
    assert _previous_label(str(tmp_path)) == ""


def test_named_branch_is_one_spawn(tmp_path, probes):
    cwd = _repo(tmp_path)

    assert git_probe.branch(cwd) == "main"
    assert len(probes) == 1
    assert _previous_label(cwd) == "main"


def test_unborn_branch_keeps_its_name(tmp_path, probes):
    cwd = _repo(tmp_path, commit=False)

    assert git_probe.branch(cwd) == "main"
    assert _previous_label(cwd) == "main"


def test_detached_head_is_the_short_hash(tmp_path, probes):
    cwd = _repo(tmp_path)
    _git("checkout", "-q", "--detach", cwd=tmp_path)
    short = _git("rev-parse", "--short", "HEAD", cwd=tmp_path)

    assert git_probe.branch(cwd) == short
    assert len(probes) == 2
    assert _previous_label(cwd) == short


def test_branch_sharing_a_tag_name_is_not_disambiguated(tmp_path):
    cwd = _repo(tmp_path)
    _git("tag", "release", cwd=tmp_path)
    _git("checkout", "-q", "-b", "release", cwd=tmp_path)

    assert git_probe.branch(cwd) == "release"
    assert _previous_label(cwd) == "release"


def test_missing_directory_spawns_nothing(tmp_path, probes):
    assert git_probe.branch(str(tmp_path / "gone")) == ""
    assert probes == []
