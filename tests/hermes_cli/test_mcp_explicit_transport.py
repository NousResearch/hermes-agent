"""Explicit protocol selection never changes the configured destination."""
import argparse
from unittest.mock import Mock

import pytest

from hermes_cli import mcp_config
from hermes_cli.subcommands.mcp import build_mcp_parser
from hermes_cli.web_models import MCPServerCreate
from hermes_cli.web_server_mcp import normalize_mcp_server_create
from pydantic import ValidationError


URL = "http://localhost:8765/sse"


def parse(*argv):
    parser = argparse.ArgumentParser()
    build_mcp_parser(parser.add_subparsers(), cmd_mcp=mcp_config.cmd_mcp_add)
    return parser.parse_args(["mcp", "add", "editor", *argv])


@pytest.mark.parametrize("transport", [None, "http", "sse"])
def test_cli_selects_transport_before_probe_and_save(monkeypatch, transport):
    args = parse("--url", URL, *(["--transport", transport] if transport else []))
    monkeypatch.setattr("hermes_cli.profiles_run_elsewhere.exit_if_profile_runs_elsewhere", Mock())
    monkeypatch.setattr(mcp_config, "_get_mcp_servers", lambda: {})
    monkeypatch.setattr(mcp_config, "_configure_http_auth", lambda *args: True)
    expected = {"url": URL, **({"transport": "sse"} if transport == "sse" else {})}
    def probe_config(name, config, **kwargs):
        assert config == expected
        return [("tool", "description")]
    probe = Mock(side_effect=probe_config)
    save = Mock(return_value=True)
    monkeypatch.setattr(mcp_config, "_probe_single_server", probe)
    monkeypatch.setattr(mcp_config, "_save_mcp_server", save)
    monkeypatch.setattr(mcp_config, "_choose_tools", lambda *args: 1)
    monkeypatch.setattr(mcp_config, "record_mcp_install", Mock())
    mcp_config.cmd_mcp_add(args)
    probe.assert_called_once()
    save.assert_called_once_with("editor", {**expected, "enabled": True})


def test_cli_does_not_probe_stdio_with_http_transport(monkeypatch, capsys):
    monkeypatch.setattr("hermes_cli.profiles_run_elsewhere.exit_if_profile_runs_elsewhere", Mock())
    probe = Mock()
    monkeypatch.setattr(mcp_config, "_probe_single_server", probe)
    mcp_config.cmd_mcp_add(parse("--command", "example", "--transport", "sse"))
    probe.assert_not_called()
    assert "requires an HTTP/SSE URL" in capsys.readouterr().out


@pytest.mark.parametrize("transport", [None, "http", "sse"])
def test_dashboard_normalizes_exact_url(transport):
    name, cfg, bearer = normalize_mcp_server_create(
        MCPServerCreate(name="editor", url=URL, transport=transport))
    assert name == "editor" and bearer is None
    assert cfg == {"url": URL, **({"transport": "sse"} if transport == "sse" else {})}


def test_dashboard_refuses_unknown_and_stdio_protocol():
    with pytest.raises(ValidationError):
        MCPServerCreate(name="editor", url=URL, transport="windows")
    with pytest.raises(ValueError, match="requires a URL"):
        normalize_mcp_server_create(MCPServerCreate(name="editor", command="example", transport="sse"))


@pytest.mark.parametrize("legacy_sse", [False, True])
def test_configured_endpoint_real_transport(hermes_home, legacy_sse):
    from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
    from tools.mcp.manager import discover_mcp_tools
    from tools.registry import registry
    import json
    with reset_mcp_state(), RunningFakeHttpMcpServer(legacy_sse=legacy_sse) as server:
        config = normalize_mcp_server_create(MCPServerCreate(
            name="editor", url=server.url, transport="sse" if legacy_sse else None))[1]
        assert config["url"] == server.url
        hermes_home.write_config({"mcp_servers": {"editor": config}})
        discover_mcp_tools()
        result = json.loads(registry.dispatch("mcp__editor__read_item", {"item_id": "same-origin"}))
        assert json.loads(result["result"])["item_id"] == "same-origin"


def test_acp_already_preserves_explicit_sse_and_owner_url():
    from gateway.session_local_mcp import _configs
    server = {"name": "editor", "type": "sse", "url": URL,
              "headers": [{"name": "X-Example", "value": "same-origin-only"}]}
    assert _configs([server], {0: "private"}, "/tmp")["private"] == {
        "url": URL, "transport": "sse", "headers": {"X-Example": "same-origin-only"},
        "connect_timeout": 15, "timeout": 30, "lazy": False}
