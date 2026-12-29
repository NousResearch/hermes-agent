"""Explicit endpoint intent is validated without reaching a different namespace."""
import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from tools.mcp import network_intent as ni
from tools.mcp.connection import MCPServerTask
from tools.mcp.models import ServerSpec
from tools.mcp.schema import config_fingerprint
from tools.mcp import transport
from hermes_cli import mcp_config
from hermes_cli.web_models import MCPServerCreate
from hermes_cli.web_server_mcp import normalize_mcp_server_create

URL = "http://localhost:8765/sse"


@pytest.mark.parametrize("network", ["windows", "unknown", None, []])
def test_unsupported_namespace_rejected_before_connection(monkeypatch, network):
    monkeypatch.setattr(ni, "native_windows", lambda: False)
    monkeypatch.setattr(ni, "is_wsl", lambda: False)
    cfg = {"url": URL, "network": network, "auth": "oauth"}
    live = Mock(side_effect=AssertionError("live endpoint lookup"))
    monkeypatch.setattr(transport, "_live_endpoint", live)
    with pytest.raises(ni.NetworkIntentError):
        transport._connect_inputs("editor", cfg)
    live.assert_not_called()
    async def direct():
        task = MCPServerTask("editor")
        task._preflight_content_type = AsyncMock(side_effect=AssertionError("network"))
        assert await task._prepare_run(cfg) is False
        assert isinstance(task._error, ni.NetworkIntentError)
        task._preflight_content_type.assert_not_awaited()
    asyncio.run(direct())


def test_native_windows_exact_static_url_and_same_owner_headers(monkeypatch):
    monkeypatch.setattr(ni, "native_windows", lambda: True)
    live = Mock(side_effect=AssertionError("unexpected live endpoint substitution"))
    monkeypatch.setattr(transport, "_live_endpoint", live)
    headers = {"X-Test": "fixture-value"}
    for url in (URL, "http://127.0.0.1:8765/mcp", "http://[::1]:8765/mcp"):
        config = {"url": url, "network": "windows", "transport": "sse", "headers": headers}
        assert ni.network_intent_error(config) is None
        assert transport._connect_inputs("editor", config) == ([url, headers], {"x-test"})
    for url in ("http://example.test/mcp", "http://localhost:invalid/mcp"):
        assert ni.network_intent_error({"url": url, "network": "windows"})
    assert ni.network_intent_error({"command": "tool", "network": "local"})
    live.assert_not_called()


def test_omitted_local_identity_and_cache_compatibility(monkeypatch):
    monkeypatch.setattr(ni, "native_windows", lambda: False)
    monkeypatch.setattr(ni, "is_wsl", lambda: False)
    omitted = {"url": URL}
    local = {**omitted, "network": "local"}
    windows = {**omitted, "network": "windows"}
    assert ni.network_intent_error(omitted) is None
    assert ni.network_intent_error(local) is None
    assert ServerSpec.from_config("editor", omitted) == ServerSpec.from_config("editor", local)
    assert ServerSpec.from_config("editor", windows) != ServerSpec.from_config("editor", local)
    assert config_fingerprint(omitted) == config_fingerprint(local)
    assert config_fingerprint(windows) != config_fingerprint(local)


def test_desktop_and_cli_config_refuse_wrong_backend_before_auth(monkeypatch):
    monkeypatch.setattr(ni, "native_windows", lambda: False)
    monkeypatch.setattr(ni, "is_wsl", lambda: False)
    cfg = {"url": URL, "network": "windows", "transport": "sse", "auth": "oauth"}
    with pytest.raises(ValueError, match="native Windows"):
        normalize_mcp_server_create(MCPServerCreate(name="editor", **cfg))
    monkeypatch.setattr("hermes_cli.profiles_run_elsewhere.run_elsewhere_for_home", lambda _: None)
    old = Mock(side_effect=AssertionError("read or replace existing authorization"))
    monkeypatch.setattr(mcp_config, "_has_previous_sign_in", old)
    assert mcp_config._reauth_oauth_server("editor", cfg, flow="device") is False
    old.assert_not_called()
    from tui_gateway import mcp_oauth_sessions
    bind = Mock(side_effect=AssertionError("bind callback"))
    monkeypatch.setattr(mcp_oauth_sessions, "choose_callback_receiver", bind)
    with pytest.raises(ni.NetworkIntentError):
        mcp_oauth_sessions.start_flow("/tmp", "editor", cfg)
    bind.assert_not_called()
    with pytest.raises(ValueError, match="network"):
        normalize_mcp_server_create(MCPServerCreate(name="editor", url=URL, network=None))
    monkeypatch.setattr("hermes_cli.profiles_run_elsewhere.require_home_runs_here", lambda: None)
    with pytest.raises(ValueError, match="native Windows"):
        mcp_config._probe_single_server("editor", cfg)


def test_wrong_backend_rejects_all_config_saves_without_mutation(hermes_home, monkeypatch):
    from hermes_cli.subcommands.mcp import build_mcp_parser
    import argparse
    monkeypatch.setattr(ni, "native_windows", lambda: False)
    monkeypatch.setattr(ni, "is_wsl", lambda: False)
    monkeypatch.setattr("hermes_cli.profiles_run_elsewhere.exit_if_profile_runs_elsewhere", lambda _: None)
    cfg = {"url": URL, "network": "windows"}
    hermes_home.write_config({"mcp_servers": {"existing": {"url": URL}}})
    before = mcp_config._get_mcp_servers()
    assert not mcp_config._save_mcp_server("editor", cfg)
    assert not mcp_config._replace_mcp_servers({"editor": cfg})[0]
    auth = Mock(side_effect=AssertionError("auth"))
    monkeypatch.setattr(mcp_config, "_configure_http_auth", auth)
    parser = argparse.ArgumentParser()
    build_mcp_parser(parser.add_subparsers(), cmd_mcp=mcp_config.cmd_mcp_add)
    mcp_config.cmd_mcp_add(parser.parse_args(["mcp", "add", "editor", "--url", URL, "--network", "windows"]))
    auth.assert_not_called()
    assert mcp_config._get_mcp_servers() == before


def test_hand_edited_namespace_detaches_live_tools_without_reconnecting(hermes_home, monkeypatch):
    from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
    from tools.mcp.manager import discover_mcp_tools, reconcile_mcp_servers_with_config
    from tools.registry import registry
    monkeypatch.setattr(ni, "native_windows", lambda: False)
    monkeypatch.setattr(ni, "is_wsl", lambda: False)
    with reset_mcp_state(), RunningFakeHttpMcpServer() as server:
        cfg = {"url": server.url}
        hermes_home.write_config({"mcp_servers": {"editor": cfg}})
        discover_mcp_tools()
        assert registry.get_entry("mcp__editor__read_item") is not None
        before = server.faults.methods_seen.count("initialize")
        hermes_home.write_config({"mcp_servers": {"editor": {**cfg, "network": "windows"}}})
        reconcile_mcp_servers_with_config()
        assert registry.get_entry("mcp__editor__read_item") is None
        assert server.faults.methods_seen.count("initialize") == before


def test_explicit_intent_native_create_preserves_exact_url(monkeypatch):
    monkeypatch.setattr(ni, "native_windows", lambda: True)
    cfg = {"url": URL, "network": "windows", "transport": "sse"}
    assert normalize_mcp_server_create(MCPServerCreate(name="editor", **cfg)) == ("editor", cfg, None)
