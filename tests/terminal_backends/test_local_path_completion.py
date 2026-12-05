"""Terminal-subshell PATH completion in ``terminal_backends/local.py``.

A backend started by a non-interactive SSH session, systemd or a GUI launcher
inherits a PATH without ``~/.local/bin`` (only the login shell adds it), so CLIs
installed there were ``command not found`` from the terminal tool (#111778).
"""

import os
import shutil
import sys

import pytest

from agent.session_client_env import client_env_scope
from terminal_backends import local as local_mod
from terminal_backends.local import _append_missing_sane_path_entries, _make_run_env

pytestmark = pytest.mark.platforms("posix")  # POSIX PATH completion only


def test_existing_user_local_bin_appended_after_inherited_entries(monkeypatch, tmp_path):
    local_bin = tmp_path / ".local" / "bin"
    local_bin.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(local_mod, "_git_bash_bin_dirs", list)
    monkeypatch.setattr(local_mod, "_managed_runtime_path_entries", list)
    monkeypatch.setattr(local_mod, "_resolve_hermes_bin_dir", lambda: None)

    entries = _make_run_env({})["PATH"].split(os.pathsep)

    assert entries[:2] == ["/usr/bin", "/bin"]
    assert entries.count(str(local_bin)) == 1
    # Already on PATH: position kept, no duplicate appended.
    already = _append_missing_sane_path_entries(f"{local_bin}:/usr/bin").split(":")
    assert already[0] == str(local_bin) and already.count(str(local_bin)) == 1


def test_missing_user_local_bin_not_appended(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(local_mod, "_managed_runtime_path_entries", list)

    assert ".local" not in _append_missing_sane_path_entries("/usr/bin:/bin")


def test_forwarded_path_keeps_client_commands_ahead_of_gateway_venv(monkeypatch, tmp_path):
    client_bin = tmp_path / "client"
    gateway_bin = tmp_path / "gateway"
    for directory in (client_bin, gateway_bin):
        directory.mkdir()
        command = directory / "example-cli"
        command.write_text("#!/bin/sh\n")
        command.chmod(0o755)
    monkeypatch.setattr(local_mod, "_resolve_hermes_bin_dir", lambda: str(gateway_bin))
    monkeypatch.setattr(local_mod, "_HERMES_BIN_DIR_IS_PAYLOAD", False)

    with client_env_scope({"PATH": str(client_bin)}):
        path = _make_run_env({})["PATH"]

    assert shutil.which("example-cli", path=path) == str(client_bin / "example-cli")
    assert str(gateway_bin) in path.split(os.pathsep)
