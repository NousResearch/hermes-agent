"""scripts/_activation.sh hermes_bootstrap_python: where a checkout finds the Python that runs pm."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tests.pm.activation_support import bash, posix

REPO = Path(__file__).resolve().parents[2]


def _store_python(store: Path) -> Path:
    python = store / "python-3.13.0" / "bin" / "python3"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\n")
    python.chmod(0o755)
    return python


def _bootstrap_python(repo: Path, ostype: str, **env: str) -> subprocess.CompletedProcess:
    script = f'OSTYPE={ostype}; . "{posix(REPO / "scripts" / "_activation.sh")}"; hermes_bootstrap_python "$1"'
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("HERMES_", "LOCALAPPDATA"))}
    return subprocess.run([bash(), "-c", script, "bash", posix(repo)], env={**clean, **env},
                          capture_output=True, text=True, timeout=30, check=False)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "clone").mkdir()
    return tmp_path / "clone"


def test_windows_clone_outside_the_install_finds_the_installers_store(repo: Path, tmp_path: Path):
    # install.ps1 puts the store in %LOCALAPPDATA%/hermes/tools; ~/.hermes does not exist on Windows.
    local = tmp_path / "AppData" / "Local"
    python = _store_python(local / "hermes" / "tools")
    result = _bootstrap_python(repo, "msys", HOME=str(tmp_path / "home"), LOCALAPPDATA=str(local))
    assert result.stdout.strip() == str(python), result.stderr


def test_hermes_home_still_wins_on_windows(repo: Path, tmp_path: Path):
    _store_python(tmp_path / "AppData" / "Local" / "hermes" / "tools")
    python = _store_python(tmp_path / "custom" / "tools")
    result = _bootstrap_python(repo, "msys", HOME=str(tmp_path / "home"),
                               LOCALAPPDATA=str(tmp_path / "AppData" / "Local"), HERMES_HOME=str(tmp_path / "custom"))
    assert result.stdout.strip() == str(python), result.stderr


def test_posix_default_is_dot_hermes(repo: Path, tmp_path: Path):
    python = _store_python(tmp_path / "home" / ".hermes" / "tools")
    result = _bootstrap_python(repo, "linux-gnu", HOME=str(tmp_path / "home"),
                               LOCALAPPDATA=str(tmp_path / "AppData" / "Local"))
    assert result.stdout.strip() == str(python), result.stderr
