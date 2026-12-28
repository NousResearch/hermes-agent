"""An editor sends only the MCP server kinds ``initialize`` advertises (#124910, #137500)."""
import pytest
from acp.agent.router import build_agent_router

from acp_adapter.gateway_server import GatewayACPAgent
from gateway.session_local_mcp import validate_servers


@pytest.mark.asyncio
async def test_every_remote_mcp_kind_the_owner_accepts_is_advertised():
    router = build_agent_router(GatewayACPAgent(), use_unstable_protocol=True)
    reply = await router("initialize", {"protocolVersion": 1}, False)
    advertised = reply.model_dump(by_alias=True, exclude_none=True)["agentCapabilities"].get("mcpCapabilities", {})
    for kind in ("http", "sse"):
        validate_servers([{"type": kind, "name": "remote", "url": "https://example.com/mcp", "headers": []}])
        assert advertised.get(kind) is True, f"an editor drops its {kind} servers"
