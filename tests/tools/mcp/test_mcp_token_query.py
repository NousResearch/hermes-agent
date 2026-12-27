"""Regression tests for the MCP ``token`` config field.

Covers #61562: when an HTTP/SSE/Streamable HTTP MCP server is configured with a
separate ``token`` value, the client must append ``?token=<token>`` to the
request URL, matching the Windmill convention. The token must also take
precedence over any token already embedded in the saved URL so duplicate tokens
are not sent.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from urllib.parse import parse_qsl

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.connection import MCPServerTask
from tools.mcp.errors import InvalidMcpUrlError, _mcp_url_with_token
from tools.mcp.manager import discover_mcp_tools, get_mcp_status, mcp_servers_ready, register_mcp_servers
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


class TestMcpUrlWithToken:
    def test_no_token_returns_url_unchanged(self):
        url = "https://example.com/mcp"
        assert _mcp_url_with_token(url, None) is url
        assert _mcp_url_with_token(url, "") == url

    def test_appends_token_to_bare_url(self):
        assert _mcp_url_with_token("https://example.com/mcp", "abc123") == (
            "https://example.com/mcp?token=abc123"
        )

    def test_preserves_other_query_params(self):
        assert _mcp_url_with_token("https://example.com/mcp?foo=bar", "tok") == (
            "https://example.com/mcp?foo=bar&token=tok"
        )

    def test_replaces_existing_token_case_insensitive(self):
        assert _mcp_url_with_token(
            "https://example.com/mcp?TOKEN=old&x=1", "new"
        ) == "https://example.com/mcp?x=1&token=new"

    def test_non_string_token_is_coerced(self):
        assert _mcp_url_with_token("https://example.com/mcp", 12345) == (
            "https://example.com/mcp?token=12345"
        )

    @pytest.mark.parametrize("url", [None, 123, {}, "http://[broken?token=old"])
    def test_invalid_config_url_fails_before_query_token_construction(self, url):
        server = MCPServerTask("windmill-test")
        assert not asyncio.run(server._prepare_run({"url": url, "token": "secret"}))
        assert isinstance(server._error, InvalidMcpUrlError)
        assert server._ready.is_set()


def test_profile_query_tokens_stay_isolated_and_rotation_rebinds(tmp_path, monkeypatch, caplog):
    from urllib.parse import parse_qsl, urlsplit
    from agent.secret_scope import (
        build_profile_secret_scope, is_multiplex_active, reset_secret_scope,
        set_multiplex_active, set_secret_scope,
    )
    from hermes_cli.mcp_config import _bearer_auth_token_ref, _save_bearer_auth_token, _save_mcp_server
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tools.mcp.handlers import _same_server_route
    from tools.mcp.transport import _connect_inputs, _load_mcp_config, _require_rendered_remote

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    homes = [tmp_path / ".hermes", tmp_path / ".hermes/profiles/worker"]
    monkeypatch.setenv("HERMES_HOME", str(homes[0]))
    tokens = ["profile-a /+&", "profile-b =?"]
    for home, value in zip(homes, tokens):
        home.mkdir(parents=True, exist_ok=True)
        (home / "profile.yaml").write_text("name: query-test\n", encoding="utf-8")
        home_token = set_hermes_home_override(home)
        try:
            _save_bearer_auth_token("windmill-test", value)
            assert _save_mcp_server("windmill-test", {
                "url": "https://example.test/mcp?token=old-embedded-secret&x=1", "auth": "query",
                "token": _bearer_auth_token_ref("windmill-test"),
            })
            assert value not in (home / "config.yaml").read_text(encoding="utf-8")
        finally:
            reset_hermes_home_override(home_token)

    active = is_multiplex_active()
    set_multiplex_active(True)
    server = MCPServerTask("windmill-test")
    configs = []
    try:
        for index in (0, 1, 0):
            home = homes[index]
            home_token = set_hermes_home_override(home)
            secret_token = set_secret_scope(build_profile_secret_scope(home), profile_home=str(home))
            try:
                config = _require_rendered_remote(server.name, _load_mcp_config()[server.name])
                configs.append(config)
                inputs, _ = _connect_inputs(server.name, config)
                assert dict(parse_qsl(urlsplit(inputs[0]).query))["token"] == tokens[index]
                if len(configs) == 1:
                    server._config = config
                assert _same_server_route(server, config) == (index == 0)
                if len(configs) == 3:
                    _save_bearer_auth_token(server.name, "rotated-a")
                    rotated_scope = set_secret_scope(build_profile_secret_scope(home), profile_home=str(home))
                    try:
                        with caplog.at_level("INFO", logger="tools.mcp.client"):
                            refreshed = server._refresh_remote_config(config)
                        assert refreshed["token"] == "rotated-a"
                        assert not _same_server_route(server, config)
                        assert "definition changed in config.yaml" in caplog.text
                        assert "old-embedded-secret" not in caplog.text
                    finally:
                        reset_secret_scope(rotated_scope)
            finally:
                reset_secret_scope(secret_token)
                reset_hermes_home_override(home_token)
        assert configs[0] == configs[2] and configs[0]["token"] != configs[1]["token"]
        with pytest.raises(ValueError, match="MISSING_QUERY_TOKEN"):
            _require_rendered_remote(server.name, {"url": "https://example.test/mcp", "token": "${MISSING_QUERY_TOKEN}"})
    finally:
        set_multiplex_active(active)


def _call(name: str, args: dict) -> dict:
    entry = registry.get_entry(name)
    assert entry is not None, f"tool {name} missing"
    raw = entry.handler(args)
    return raw if isinstance(raw, dict) else json.loads(raw)


def _seen_tokens(server: RunningFakeHttpMcpServer) -> set[str]:
    return {dict(parse_qsl(query)).get("token", "") for query in server.faults.query_strings_seen}


def test_streamable_http_requests_carry_the_token_query_param_and_logs_mask_it(hermes_home, caplog) -> None:
    """Every Streamable HTTP request reaches the server with ``?token=...`` while debug logs never show it."""
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({"mcp_servers": {"windmill": {
            "url": f"{srv.url}?token=stale-embedded&x=1", "token": "windmill-secret", "trust": "full",
        }}})
        with caplog.at_level("DEBUG", logger="tools.mcp.client"):
            discover_mcp_tools()
            assert "windmill" in mcp_servers_ready()
            out = _call("mcp__windmill__read_item", {"item_id": "q1"})

        assert json.loads(out["result"])["item_id"] == "q1"
        assert _seen_tokens(srv) == {"windmill-secret"}
        assert "windmill-secret" not in caplog.text
        assert "stale-embedded" not in caplog.text


def test_rejected_query_token_is_reported_as_rejected_credentials(hermes_home) -> None:
    """A refused ``token`` tells the user to fix that token, not to configure another auth method."""
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.require_bearer = "something-else"
        hermes_home.write_config({"mcp_servers": {"windmill": {
            "url": srv.url, "token": "windmill-secret", "trust": "full", "skip_preflight": True,
        }}})
        discover_mcp_tools()
        row = next(row for row in get_mcp_status() if row["name"] == "windmill")

    assert not row["connected"]
    assert "credentials rejected (HTTP 401" in row["error"]
    assert "windmill-secret" not in row["error"]


def test_sse_requests_carry_the_token_query_param(hermes_home) -> None:
    """The legacy SSE transport also reaches the server with ``?token=...``."""
    with RunningFakeHttpMcpServer(legacy_sse=True) as srv:
        assert register_mcp_servers({"windmill_sse": {
            "url": srv.url, "token": "windmill-secret", "transport": "sse", "trust": "full",
        }})
        out = _call("mcp__windmill_sse__read_item", {"item_id": "s1"})

        assert json.loads(out["result"])["item_id"] == "s1"
        # The SSE stream request is client-built; later message POSTs use the server-advertised endpoint.
        assert dict(parse_qsl(srv.faults.query_strings_seen[0]))["token"] == "windmill-secret"
