"""Unquoted YAML numbers, booleans and dates in an ``mcp_servers`` entry reach the server as the text the user wrote."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import hermes_yaml
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, multiplex_profiles, reset_mcp_state, scoped_home
from tools.mcp.manager import discover_mcp_tools, mcp_servers_ready
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_stdio_server_starts_with_unquoted_args_and_env(hermes_home, tmp_path: Path) -> None:
    config = f"""
mcp_servers:
  local:
    command: {json.dumps(sys.executable)}
    args: [-m, tests.tools.mcp.fixtures.fake_mcp_server, --port, 8080, --verbose, true, --since, 2022-06-28]
    env: {{FAKE_NUM: 0, FAKE_FLAG: false, FAKE_EMPTY: }}
    trust: full
"""
    homes = [tmp_path / "first", tmp_path / "second"]
    with multiplex_profiles():
        for home in homes:  # the second profile compares its config with the first one's running server
            home.mkdir()
            (home / "config.yaml").write_text(config, encoding="utf-8")
            with scoped_home(home):
                discover_mcp_tools()
                assert "local" in mcp_servers_ready()
        with scoped_home(homes[0]):
            entry = registry.get_entry("mcp__local__env_snapshot")
            assert entry is not None
            out = entry.handler({"keys": ["FAKE_NUM", "FAKE_FLAG", "FAKE_EMPTY"]})
    values = json.loads((out if isinstance(out, dict) else json.loads(out))["result"])
    assert values == {"FAKE_NUM": "0", "FAKE_FLAG": "false", "FAKE_EMPTY": ""}


def test_http_server_connects_with_unquoted_header_values(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config(hermes_yaml.safe_load(f"""
mcp_servers:
  remote:
    url: {srv.url}
    headers: {{Notion-Version: 2022-06-28, X-Api-Version: 2, X-Debug: true}}
"""))
        discover_mcp_tools()
        assert "remote" in mcp_servers_ready()
        expected = {"notion-version": "2022-06-28", "x-api-version": "2", "x-debug": "true"}
        assert srv.faults.custom_headers_seen
        for seen in srv.faults.custom_headers_seen:  # preflight probe and every session request
            assert {key: seen.get(key) for key in expected} == expected
