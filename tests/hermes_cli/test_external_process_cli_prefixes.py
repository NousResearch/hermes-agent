"""``claude setup-token`` runs a Claude Code CLI found outside PATH.

A backend started by a macOS LaunchAgent or spawned by Hermes Desktop inherits a bare PATH that
carries none of Claude Code's install prefixes (``~/.local/bin``, ``~/.claude/local``, ...).
Reported against hermes-plugin-claude-subscription-directsdk#32. The external-process provider
half is in ``test_external_process_auth_status.py``.
"""

from __future__ import annotations

import subprocess

import pytest


def _install(directory) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    exe = directory / "claude"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    return str(exe)


@pytest.fixture
def service_launch(tmp_path, monkeypatch):
    """The user's home holds ``~/.local/bin/claude``; the process PATH carries no install prefix."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    return _install(tmp_path / ".local" / "bin")


@pytest.mark.platforms("posix")
def test_setup_token_runs_claude_from_an_install_prefix(service_launch, monkeypatch):
    import agent.anthropic_credentials as creds

    ran: list[list[str]] = []
    monkeypatch.setattr(creds.subprocess, "run", lambda argv, *a, **k: ran.append(argv) or subprocess.CompletedProcess(argv, 0))
    monkeypatch.setattr(creds, "read_claude_code_credentials", lambda: None)

    creds.run_oauth_setup_token()
    assert ran == [[service_launch, "setup-token"]]
