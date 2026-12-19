"""`uv lock` fetches core's git-sourced requirements; a failed fetch is retried, then explained (#167508)."""
from __future__ import annotations

import io
import os
from pathlib import Path
import shutil
import sys

import pytest

from pm import environment
from pm.environment import GIT_FETCH_ATTEMPTS, PythonEnvironment
from pm.package import InstallError


@pytest.mark.parametrize("streamed", [False, True], ids=["captured", "streamed"])
def test_a_failed_git_fetch_is_retried_then_named_as_a_network_problem(tmp_path, monkeypatch, streamed):
    uv = shutil.which("uv")
    assert uv, "this test drives the real uv"
    missing = "http://127.0.0.1:9/psutil.git"  # the discard port: git's connection is refused, like a reset link
    source = tmp_path / "source"
    source.mkdir()
    (source / "pyproject.toml").write_text(
        '[project]\nname="git-root"\nversion="1"\nrequires-python=">=3.11"\n'
        f'dependencies=["psutil @ git+{missing}"]\n[tool.uv]\npackage=false\n', encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("UV_", "PYTHON")) and key != "VIRTUAL_ENV"}
    env.update(HOME=str(home), USERPROFILE=str(home), XDG_CONFIG_HOME=str(home), XDG_CONFIG_DIRS=str(home))
    waits: list[float] = []
    monkeypatch.setattr(environment.time, "sleep", waits.append)
    # A real install streams uv's output and keeps only a bounded tail; a git error must survive it.
    padding = io.StringIO()
    lock_env = PythonEnvironment(uv=Path(uv), python=Path(sys.executable), destination=tmp_path / "venv",
                                 cache=tmp_path / "cache", env=env, output=padding if streamed else None)

    with pytest.raises(InstallError) as caught:
        lock_env.lock(source, timeout=120)

    assert len([w for w in waits if w >= 1]) == GIT_FETCH_ATTEMPTS - 1  # the stream's own polls are shorter
    assert f"could not download {missing}" in caught.value.cause
    assert "network problem" in caught.value.remedy
    # A missing repository is not a network problem: uv's own error, no retry, no network advice.
    assert environment.git_fetch_failure(
        "error: Git operation failed\n  Caused by: failed to clone into: /c/git-v0\n  Caused by: process didn't exit "
        "successfully: `git fetch file:///nowhere.git`\n--- stderr\nfatal: '/nowhere.git' does not appear to be a "
        "git repository") is None
