"""MCP stdio servers keep the Windows "no cwd lookup" switch, and the command resolver honours it."""

from __future__ import annotations

import pytest

from tools.mcp.transport import _build_safe_env, _resolve_stdio_command

_SWITCH = "NoDefaultCurrentDirectoryInExePath"


def test_stdio_server_env_keeps_the_cwd_lookup_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_SWITCH, "1")
    env = _build_safe_env(None)
    assert any(key.upper() == _SWITCH.upper() for key in env), sorted(env)


@pytest.mark.platforms("windows")
def test_bare_command_never_resolves_to_a_copy_in_the_cwd(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A per-server PATHEXT sends resolution through the config-PATHEXT walk; a copy that exists only
    in the cwd must not be picked, so the spawn stays bare and CreateProcess searches PATH only."""
    monkeypatch.setenv(_SWITCH, "1")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "probe-tool.probe").write_bytes(b"")
    empty_bin = tmp_path / "bin"
    empty_bin.mkdir()
    monkeypatch.chdir(repo)
    env = _build_safe_env({"PATH": str(empty_bin), "PATHEXT": ".PROBE"})
    command, _ = _resolve_stdio_command("probe-tool", env)
    assert command == "probe-tool"
