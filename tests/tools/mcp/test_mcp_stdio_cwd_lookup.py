"""MCP stdio servers keep the Windows "no cwd lookup" switch, and the command resolver honours it."""

from __future__ import annotations

import os

import pytest

from tools.mcp.transport import _build_safe_env, _resolve_stdio_command, _which_with_config_pathext

_SWITCH = "NoDefaultCurrentDirectoryInExePath"


def test_stdio_server_env_keeps_the_cwd_lookup_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_SWITCH, "1")
    env = _build_safe_env(None)
    assert any(key.upper() == _SWITCH.upper() for key in env), sorted(env)


@pytest.mark.parametrize("path_arg", [None, "", os.pathsep, "{bin}" + os.pathsep])
def test_switch_skips_empty_path_components(path_arg, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Absent, empty or trailing-separator PATH means the cwd; with the switch the walk skips it."""
    _cwd_with_probe(tmp_path, monkeypatch)
    path_arg = None if path_arg is None else path_arg.format(bin=tmp_path / "bin")
    env = {"PATHEXT": ".probe", _SWITCH: "1"}  # lowercase: case-sensitive hosts
    assert _which_with_config_pathext("probe-tool", path_arg, env) is None
    del env[_SWITCH]
    assert _which_with_config_pathext("probe-tool", path_arg, env) == os.path.join(os.curdir, "probe-tool.probe")


def test_switch_keeps_an_explicit_dot_path_entry(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    _cwd_with_probe(tmp_path, monkeypatch)
    env = {"PATHEXT": ".probe", _SWITCH: "1"}  # lowercase: case-sensitive hosts
    assert _which_with_config_pathext("probe-tool", os.curdir, env) == os.path.join(os.curdir, "probe-tool.probe")


def _cwd_with_probe(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (tmp_path / "bin").mkdir()
    probe = repo / "probe-tool.probe"
    probe.write_bytes(b"")
    probe.chmod(0o755)
    monkeypatch.chdir(repo)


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
