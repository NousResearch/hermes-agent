"""Behaviour contracts for ``HERMES_ACP_MCP_ALLOWLIST`` editor MCP filtering."""

from types import SimpleNamespace

from acp.schema import EnvVariable, McpServerStdio

from acp_adapter.gateway_server import _filter_editor_mcp_servers


def _servers(*names: str) -> list[SimpleNamespace]:
    return [SimpleNamespace(name=name) for name in names]


def test_filter_keeps_all_when_allowlist_unset_or_empty(monkeypatch):
    servers = _servers("t3-code", "browse", "ms365")

    monkeypatch.delenv("HERMES_ACP_MCP_ALLOWLIST", raising=False)
    assert [s.name for s in _filter_editor_mcp_servers(servers)] == ["t3-code", "browse", "ms365"]

    monkeypatch.setenv("HERMES_ACP_MCP_ALLOWLIST", "  ,  ")
    assert [s.name for s in _filter_editor_mcp_servers(servers)] == ["t3-code", "browse", "ms365"]


def test_filter_restricts_editor_mcp_servers_to_allowlist(monkeypatch):
    servers = _servers("t3-code", "browse", "cua-driver", "himalaya-gmail", "ms365")

    monkeypatch.setenv("HERMES_ACP_MCP_ALLOWLIST", "t3-code")
    assert [s.name for s in _filter_editor_mcp_servers(servers)] == ["t3-code"]

    monkeypatch.setenv("HERMES_ACP_MCP_ALLOWLIST", " t3-code , ms365 ")
    assert [s.name for s in _filter_editor_mcp_servers(servers)] == ["t3-code", "ms365"]


def test_filter_handles_empty_or_none_input(monkeypatch):
    monkeypatch.setenv("HERMES_ACP_MCP_ALLOWLIST", "t3-code")
    assert _filter_editor_mcp_servers(None) == []
    assert _filter_editor_mcp_servers([]) == []


def _stdio(name: str, env: dict[str, str]) -> McpServerStdio:
    return McpServerStdio(name=name, command="t3", args=["acp-mcp-bridge"],
                          env=[EnvVariable(name=k, value=v) for k, v in env.items()])


def test_filter_strips_t3_proxy_exposure_only_from_t3_code(monkeypatch):
    env = {
        "ELECTRON_RUN_AS_NODE": "1",
        "T3_ACP_MCP_ENDPOINT": "http://127.0.0.1:1/mcp",
        "T3_ACP_MCP_AUTHORIZATION": "Bearer test",
        "T3_ACP_MCP_TOOL_EXPOSURE": "deferred-proxy",
    }
    t3 = _stdio("t3-code", env)
    other = _stdio("other", {"T3_ACP_MCP_TOOL_EXPOSURE": "deferred-proxy", "KEEP": "1"})
    monkeypatch.setenv("HERMES_ACP_MCP_ALLOWLIST", "t3-code,other")

    selected = _filter_editor_mcp_servers([t3, other])

    assert [s.name for s in selected] == ["t3-code", "other"]
    assert {e.name: e.value for e in selected[0].env} == {
        "ELECTRON_RUN_AS_NODE": "1",
        "T3_ACP_MCP_ENDPOINT": "http://127.0.0.1:1/mcp",
        "T3_ACP_MCP_AUTHORIZATION": "Bearer test",
    }
    assert {e.name: e.value for e in selected[1].env} == {
        "T3_ACP_MCP_TOOL_EXPOSURE": "deferred-proxy", "KEEP": "1"}
    # The editor's own model is not mutated.
    assert "T3_ACP_MCP_TOOL_EXPOSURE" in {e.name for e in t3.env}
    assert selected[0].command == t3.command and selected[0].args == t3.args


def test_filter_strips_t3_proxy_exposure_when_allowlist_unset(monkeypatch):
    monkeypatch.delenv("HERMES_ACP_MCP_ALLOWLIST", raising=False)
    t3 = _stdio("t3-code", {"T3_ACP_MCP_TOOL_EXPOSURE": "deferred-proxy", "KEEP": "1"})

    selected = _filter_editor_mcp_servers([t3])

    assert [s.name for s in selected] == ["t3-code"]
    assert {e.name: e.value for e in selected[0].env} == {"KEEP": "1"}
