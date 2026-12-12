"""ACP editor MCP servers keep the 30s default when unconfigured and honor timeouts.mcp.tool_call when set.

Regression for #166736.
"""
from types import SimpleNamespace

from agent.deadline import MAX_SAFE_TIMEOUT_S
from agent.tool_dispatch_helpers import _extend_tool_timeout
from gateway.session_local_mcp import _configs, session_scope
from gateway.session_policy import bind_launch_key, build_policy, policy_scope
from hermes_cli.config import atomic_config_write, get_config_path
from tools.mcp.models import _resolve_tool_timeout, get_runtime_store
from tools.mcp.transport import _resolve_http_read_timeout
from tools.registry import registry


def _editor_policy(authority, sid, spec, cwd):
    private = {}
    result = build_policy(
        {
            "source": "acp",
            "cwd": str(cwd),
            "model": "local",
            "toolsets": [],
            "editor": {"mcp_servers": [spec]},
        },
        {},
        private_secrets=private,
    )
    return bind_launch_key(authority, sid, result, None, config_secrets=private)


def test_editor_mcp_configs_preserve_30s_default_and_honor_configured_timeout(tmp_path):
    """Unconfigured profiles keep the 30s editor MCP cap; explicit timeouts.mcp.tool_call overrides it."""
    servers = [
        {"name": "local-stdio", "type": "stdio", "command": "mcp-bin", "args": [], "env": []},
        {"name": "remote-http", "type": "http", "url": "https://editor.example/mcp", "headers": []},
        {"name": "remote-sse", "type": "sse", "url": "https://editor.example/sse", "headers": []},
    ]
    names = {0: "editor_local_0", 1: "editor_http_1", 2: "editor_sse_2"}

    default_configs = _configs(servers, names, str(tmp_path))
    for cfg in default_configs.values():
        assert cfg["connect_timeout"] == 5
        assert cfg["lazy"] is False
        assert "tool_timeout" not in cfg
        assert _resolve_tool_timeout(cfg) == 30.0

    atomic_config_write(get_config_path(), {"timeouts": {"mcp": {"tool_call": 600}}})
    configured_configs = _configs(servers, names, str(tmp_path))
    for key, cfg in configured_configs.items():
        assert _resolve_tool_timeout(cfg) == 600.0
        if key in ("editor_http_1", "editor_sse_2"):
            assert _resolve_http_read_timeout(cfg) == 600.0

    atomic_config_write(get_config_path(), {"timeouts": {"mcp": {"tool_call": 0}}})
    unbounded_configs = _configs(servers, names, str(tmp_path))
    for cfg in unbounded_configs.values():
        assert _resolve_tool_timeout(cfg) == MAX_SAFE_TIMEOUT_S


def test_editor_mcp_live_server_and_outer_executor_honor_configured_timeout(server_spec, tmp_path):
    """A live editor MCP server honors timeouts.mcp.tool_call in both MCP dispatch and the outer 420s executor."""
    atomic_config_write(get_config_path(), {"timeouts": {"mcp": {"tool_call": 600}}})
    authority = SimpleNamespace(instance_id="owned", epoch=1, profile_id="owned-profile")
    policy = _editor_policy(authority, "timeout-live", server_spec, tmp_path)
    scope = session_scope(authority, "timeout-live")
    store = get_runtime_store()

    with policy_scope(policy, authority=authority):
        scoped_servers = [srv for key, srv in store.servers.items() if isinstance(key, tuple) and key[0] == scope]
        assert len(scoped_servers) == 1
        assert scoped_servers[0].tool_timeout == 600.0

        names = [n for n in registry.get_all_tool_names() if n.startswith("mcp__")]
        assert len(names) == 1
        entry = registry.get_entry(names[0])
        assert entry is not None and entry.execution_timeout == 600.0
        assert _extend_tool_timeout(names[0], 420.0) == 600.0
        assert "PRIVATE_A" in registry.dispatch(names[0], {})
