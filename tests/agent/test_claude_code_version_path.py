"""Claude Code version detection must see the CLI from a GUI-launched process.

Anthropic gates OAuth model access on the Claude Code version in the user-agent;
reporting one below the gate returns HTTP 400. GUI launches (the desktop app,
macOS LaunchAgents) inherit a bare ``/usr/bin:/bin:/usr/sbin:/sbin`` PATH, so a
bare-name lookup found nothing and detection fell back to the stale constant.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

import agent.anthropic_adapter as adapter
from agent.anthropic_adapter import _CLAUDE_CODE_VERSION_FALLBACK, _detect_claude_code_version


def _install(directory, name: str) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def _cli_versions(monkeypatch, versions: dict[str, str]):
    """Only the given executable paths answer ``--version``; anything else is a bug."""

    def runner(cmd, *args, **kwargs):
        assert cmd[0] in versions, f"probed unexpected path: {cmd[0]}"
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=f"{versions[cmd[0]]} (Claude Code)", stderr=""
        )

    monkeypatch.setattr(adapter.subprocess, "run", runner)


def test_gui_launch_reports_installed_version_not_fallback(monkeypatch, tmp_path):
    """Bare GUI PATH, CLI only under an install prefix → real version, not the fallback."""
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    monkeypatch.setattr(adapter, "_CLAUDE_CODE_PREFIXES", (str(tmp_path / "prefix"),))
    installed = _install(tmp_path / "prefix", "claude")
    _cli_versions(monkeypatch, {installed: "2.1.290"})

    assert _detect_claude_code_version() == "2.1.290" != _CLAUDE_CODE_VERSION_FALLBACK


@pytest.mark.platforms("posix")  # PATH lookup of an extensionless shim is POSIX-only
def test_path_hit_is_probed_first(monkeypatch, tmp_path):
    """A PATH ``claude-code`` beats a stale prefix ``claude``: every PATH hit precedes every prefix."""
    on_path = _install(tmp_path / "path", "claude-code")
    stale = _install(tmp_path / "prefix", "claude")
    monkeypatch.setenv("PATH", str(tmp_path / "path"))
    monkeypatch.setattr(adapter, "_CLAUDE_CODE_PREFIXES", (str(tmp_path / "prefix"),))
    _cli_versions(monkeypatch, {on_path: "2.1.400", stale: "2.1.100"})

    assert _detect_claude_code_version() == "2.1.400"


def _oauth_user_agent_version(monkeypatch) -> str:
    """The Claude Code version a fresh process sends on a real OAuth client."""
    monkeypatch.setattr(adapter, "_claude_code_version_cache", None)
    client = adapter.build_anthropic_client("sk-ant-oat01-" + "fake-identity-probe")
    user_agent = client.default_headers["user-agent"]
    assert user_agent.startswith("claude-code/") and user_agent.endswith(" (external, cli)")
    return user_agent[len("claude-code/"):-len(" (external, cli)")]


def test_oauth_identity_without_a_cli_is_at_or_above_the_model_gate(monkeypatch):
    """No CLI found (GUI PATH, other HOME): the OAuth identity must still clear Opus 5.5's gate."""
    monkeypatch.setattr(adapter, "_claude_code_candidates", list)
    sent = tuple(int(part) for part in _oauth_user_agent_version(monkeypatch).split("."))
    assert sent >= adapter._CLAUDE_CODE_VERSION_FLOOR


@pytest.mark.parametrize(("first", "sent"), [
    ("2.1.278", "2.1.400"),          # stale release below the Opus 5.5 gate
    ("2.1.80-beta.1", "2.1.400"),    # stale prerelease: the suffix must not bypass the floor
    ("2.1.280-beta.1", "2.1.400"),   # prerelease OF the floor ranks below the floor (SemVer)
    ("2.1.300,beta", "2.1.400"),     # not a version: would ride into the header
    ("\u0662.\u0661.\u0664\u0660\u0660", "2.1.400"),  # Arabic-Indic digits: not header-safe ASCII
    ("2.1.280+...", "2.1.400"),      # malformed build metadata (empty identifiers)
    ("2.1.300-..", "2.1.400"),       # malformed prerelease (empty identifiers)
    ("02.1.300", "2.1.400"),         # leading zero is not SemVer
    ("2.1.300.9", "2.1.400"),        # four components is not SemVer
    ("2.1.280", "2.1.280"),          # the floor release itself clears the floor
    ("2.1.281-beta.1", "2.1.281-beta.1"),  # a prerelease of a later version ranks above the floor
    ("2.1.280+build.5", "2.1.280+build.5"),  # build metadata does not affect precedence
])
def test_unusable_first_cli_does_not_shadow_a_current_one(monkeypatch, tmp_path, first, sent):
    stale = _install(tmp_path / "a", "claude")
    current = _install(tmp_path / "b", "claude-code")
    monkeypatch.setattr(adapter, "_claude_code_candidates", lambda: [stale, current])
    _cli_versions(monkeypatch, {stale: first, current: "2.1.400"})

    assert _oauth_user_agent_version(monkeypatch) == sent
