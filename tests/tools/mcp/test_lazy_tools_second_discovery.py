"""A lazy server's cached tools stay registered when discovery runs again before its first call."""
import pytest

from agent.secret_scope import set_multiplex_active
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.tools.mcp.fixtures import reset_mcp_state
from tools.mcp import handlers, manager, models, schema
from tools.registry import registry


@pytest.mark.parametrize("multiplex", [False, True])
def test_second_pass_keeps_lazy_tools(tmp_path, multiplex):
    home = tmp_path / "profiles" / "p"
    home.mkdir(parents=True)
    config = {"url": "https://x.invalid/mcp", "lazy": True}
    (home / "config.yaml").write_text(
        "mcp_servers:\n  lazyprobe:\n    url: https://x.invalid/mcp\n    lazy: true\n", encoding="utf-8")
    with reset_mcp_state():
        previous = set_multiplex_active(multiplex)
        token = set_hermes_home_override(home)
        try:
            schema.write_cache_entry("lazyprobe", schema.config_fingerprint(config), tools=[
                {"name": "ping", "description": "d", "inputSchema": {"type": "object", "properties": {}}}], ttl_ms=None)
            manager.discover_mcp_tools()
            first = registry.get_tool_names_for_toolset("mcp-lazyprobe")
            assert first, "precondition: the first pass registered the cached tools"
            manager.discover_mcp_tools()
            assert models._server_key("lazyprobe") in handlers._store.lazy_configs
            assert registry.get_tool_names_for_toolset("mcp-lazyprobe") == first
        finally:
            reset_hermes_home_override(token)
            set_multiplex_active(previous)
