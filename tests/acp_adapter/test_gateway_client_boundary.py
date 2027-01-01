"""ACP refuses a gateway that does not advertise ACP session creation."""
import pytest

from acp_adapter.gateway_server import GatewayACPAgent


@pytest.mark.asyncio
async def test_unadvertised_acp_creation_is_not_relabelled_as_cli(tmp_path):
    agent = GatewayACPAgent()
    calls = []

    class RPC:
        async def rpc(self, method, **params):
            calls.append((method, params))
            return {"session_create": {"sources": ["cli", "tui", "gui"]}}

    agent._gateway = RPC()
    with pytest.raises(Exception, match="acp_policy_unavailable"):
        await agent.new_session(cwd=str(tmp_path), mcp_servers=[])
    assert calls == [("runtime.describe", {})]
