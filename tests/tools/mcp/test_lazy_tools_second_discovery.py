"""A lazy server's cached tools stay registered when discovery runs again before its first call,
for as long as its config entry is the one they were registered from."""
import json

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, multiplex_profiles, reset_mcp_state, scoped_home
from tools.mcp import handlers, manager, models, schema
from tools.registry import registry

BASE = {"url": "https://x.invalid/mcp", "lazy": True}
PING, PONG = "mcp__lazyprobe__ping", "mcp__lazyprobe__pong"


@pytest.fixture
def home(tmp_path):
    path = tmp_path / "profiles" / "p"
    path.mkdir(parents=True)
    with reset_mcp_state(), scoped_home(path):
        yield path


def _discover(home, config, *, cached=True):
    """One plain discovery pass with *config* as the server's entry; returns its registered tools."""
    (home / "config.yaml").write_text(json.dumps({"mcp_servers": {"lazyprobe": config}}), encoding="utf-8")
    if cached:
        schema.write_cache_entry("lazyprobe", schema.config_fingerprint(config), tools=[
            {"name": name, "description": "d", "inputSchema": {"type": "object", "properties": {}}}
            for name in ("ping", "pong")])
    manager.discover_mcp_tools()
    return set(registry.get_tool_names_for_toolset("mcp-lazyprobe"))


def _lazy_config():
    return handlers._store.lazy_configs.get(models._server_key("lazyprobe"))


@pytest.mark.parametrize("multiplex", [False, True])
def test_second_pass_keeps_lazy_tools(home, multiplex):
    with multiplex_profiles(multiplex):
        assert _discover(home, BASE) == {PING, PONG}, "precondition: the first pass registered the cached tools"
        assert _discover(home, BASE) == {PING, PONG}
        assert _lazy_config() == BASE


@pytest.mark.parametrize("change, expected", [
    ({"url": "https://y.invalid/mcp"}, {PING, PONG}),
    ({"headers": {"X-Tenant": "b"}}, {PING, PONG}),
    ({"tools": {"exclude": ["pong"]}}, {PING}),
])
def test_changed_config_registers_lazy_tools_from_the_new_entry(home, change, expected):
    with multiplex_profiles():
        _discover(home, BASE)
        assert _discover(home, {**BASE, **change}) == expected
        assert _lazy_config() == {**BASE, **change}


def test_server_no_longer_lazy_connects_with_the_new_entry(home):
    with multiplex_profiles(), RunningFakeHttpMcpServer() as live:
        _discover(home, BASE)
        tools = _discover(home, {"url": live.url, "lazy": False}, cached=False)
        assert "mcp__lazyprobe__read_item" in tools and PING not in tools
        assert _lazy_config() is None
        assert handlers._store.servers[models._server_key("lazyprobe")].session is not None


def test_reenabled_lazy_server_gets_its_tools_back(home):
    with multiplex_profiles():
        _discover(home, BASE)
        assert _discover(home, {**BASE, "enabled": False}) == set()
        assert _discover(home, BASE) == {PING, PONG}
