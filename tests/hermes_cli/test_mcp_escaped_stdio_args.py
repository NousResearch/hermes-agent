"""``$$`` + ``{VAR}`` in MCP stdio ``args``: one persisted config through load, runtime, CLI probe, watcher."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from utils import file_signature

_ESC = "$$" + "{AUTH_HEADER}"  # built apart so no tool reads it as a ref in this file
_REF = "${AUTH_HEADER}"
_FIXTURE = Path(__file__).parents[1] / "fixtures" / "mcp_escaped_stdio_config.yaml"


@pytest.fixture
def escaped_home(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text(_FIXTURE.read_text())
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("AUTH_HEADER", "Bearer test-token")
    monkeypatch.setenv("RESOURCE_ID", "project-42")
    return tmp_path


def test_persisted_config_reaches_runtime_with_escaped_args_and_resolved_env(escaped_home):
    from hermes_cli.config import load_config
    from tools.mcp.transport import _load_mcp_config

    persisted = load_config()["mcp_servers"]["escaped-stdio"]
    assert persisted["args"][2] == "Authorization:" + _ESC  # config load defers it
    assert persisted["args"][4] == "project-42"
    assert persisted["env"]["AUTH_HEADER"] == "Bearer test-token"

    runtime = _load_mcp_config()["escaped-stdio"]  # runtime hands the child a literal ref
    assert runtime["args"][2] == "Authorization:" + _REF
    assert runtime["args"][4] == "project-42"
    assert runtime["env"]["AUTH_HEADER"] == "Bearer test-token"


def test_resolve_unescapes_stdio_child_reference_for_probe(monkeypatch):
    from hermes_cli.mcp_config import _resolve_mcp_server_config

    monkeypatch.setenv("AUTH_HEADER", "Bearer test-token")
    resolved = _resolve_mcp_server_config({
        "command": "npx",
        "args": ["--header", "Authorization:" + _ESC],
        "env": {"AUTH_HEADER": _REF},
    })
    assert resolved["args"][1] == "Authorization:" + _REF
    assert resolved["env"]["AUTH_HEADER"] == "Bearer test-token"


def test_cli_probe_matches_runtime_resolution(escaped_home, monkeypatch):
    from hermes_cli import mcp_config
    from hermes_cli.config import load_config
    from tools.mcp.transport import _load_mcp_config

    persisted = load_config()["mcp_servers"]["escaped-stdio"]
    runtime = _load_mcp_config()["escaped-stdio"]
    seen = {}

    class FakeServer:
        _tools = []

        async def shutdown(self):
            return None

    async def fake_connect(name, config):
        seen["name"], seen["config"] = name, config
        return FakeServer()

    monkeypatch.setattr("tools.mcp.runtime._ensure_mcp_loop", lambda: None)
    monkeypatch.setattr("tools.mcp.runtime._stop_mcp_loop_if_idle", lambda: None)
    monkeypatch.setattr("tools.mcp.manager._connect_server", fake_connect)
    monkeypatch.setattr("tools.mcp.runtime._run_on_mcp_loop", lambda coro, timeout: asyncio.run(coro))

    assert mcp_config._probe_single_server("escaped-stdio", persisted) == []
    probe_config = dict(seen["config"])
    probe_config.pop("connect_timeout", None)  # the probe adds its own; the rest must match runtime
    assert seen["name"] == "escaped-stdio"
    assert probe_config == runtime


def _make_cli(tmp_path, mcp_servers):
    import cli as cli_mod

    obj = object.__new__(cli_mod.HermesCLI)
    obj.config = {"mcp_servers": mcp_servers}
    obj._agent_running = False
    obj._last_config_check = 0.0
    obj._config_mcp_servers = mcp_servers
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("mcp_servers: {}\n")
    obj._config_sig = file_signature(cfg_file.stat())
    obj._reload_mcp = MagicMock()
    return obj, cfg_file


def test_watcher_does_not_false_positive_on_escaped_arg_after_unrelated_save(tmp_path, monkeypatch, capsys):
    """The watcher's expansion must match the initial full-config snapshot (the args escape keys off
    ``mcp_servers``, so the wrapper has to survive)."""
    import hermes_yaml as yaml
    from hermes_cli.config import _expand_env_vars

    monkeypatch.setenv("AUTH_HEADER", "Bearer test-token")
    raw_servers = {"todoist": {
        "command": "npx",
        "args": ["--header", "Authorization:" + _ESC],
        "env": {"AUTH_HEADER": _REF},
    }}
    initial = _expand_env_vars({"mcp_servers": raw_servers})["mcp_servers"]
    assert initial["todoist"]["args"][1] == "Authorization:" + _ESC

    obj, cfg_file = _make_cli(tmp_path, initial)
    cfg_file.write_text(yaml.safe_dump({"agent": {"reasoning_effort": "high"}, "mcp_servers": raw_servers}))
    obj._config_sig = None  # force a re-read

    with patch("hermes_cli.config.get_config_path", return_value=cfg_file):
        obj._check_config_mcp_changes()

    obj._reload_mcp.assert_not_called()
    assert obj._config_mcp_servers == initial
    assert "MCP server config changed" not in capsys.readouterr().out
