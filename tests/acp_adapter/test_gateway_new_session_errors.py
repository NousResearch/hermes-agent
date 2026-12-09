"""Regression tests for GatewayACPAgent.new_session error propagation (#166935)."""
from unittest.mock import AsyncMock

import acp
import pytest

from acp_adapter.gateway_server import GatewayACPAgent
from gateway.session_controls import _refusal_data
from hermes_cli.gateway_client import GatewayRPCError, rpc_error
from persistence.core.errors import AuthorityRefusal


def _gateway_agent(create_exc):
    async def rpc(method, **_params):
        if method == "runtime.describe":
            return {"session_create": {"sources": ["acp"]}, "capabilities": ["acp-editor-policy-v1"]}
        assert method == "session.create", method
        raise create_exc

    agent = GatewayACPAgent()
    agent._gateway = AsyncMock()
    agent._gateway.rpc.side_effect = rpc
    return agent


@pytest.mark.asyncio
async def test_new_session_invalid_params_preserves_field_and_detail(tmp_path):
    """#166935: invalid_params from session.create surfaces field/detail as JSON-RPC -32602."""
    wire_error = {
        "code": 4001,
        "message": "invalid_params",
        "data": _refusal_data(
            AuthorityRefusal(
                "invalid_params",
                field="cwd",
                detail="must be an absolute path to an existing directory",
            )
        ),
    }
    agent = _gateway_agent(rpc_error(wire_error))

    with pytest.raises(acp.RequestError) as exc_info:
        await agent.new_session(cwd=str(tmp_path), mcp_servers=[])

    assert exc_info.value.code == -32602
    assert exc_info.value.data == {
        "details": "invalid_params",
        "field": "cwd",
        "detail": "must be an absolute path to an existing directory",
    }


@pytest.mark.asyncio
async def test_new_session_invalid_params_without_field_or_detail(tmp_path):
    agent = _gateway_agent(GatewayRPCError("invalid_params", code=4001, data={"reason": "invalid_params"}))

    with pytest.raises(acp.RequestError) as exc_info:
        await agent.new_session(cwd=str(tmp_path), mcp_servers=[])

    assert exc_info.value.code == -32602
    assert exc_info.value.data == {"details": "invalid_params"}


@pytest.mark.asyncio
async def test_new_session_other_gateway_rpc_error_reraises_unchanged(tmp_path):
    original = GatewayRPCError("session_busy", code=4001, data={"reason": "session_busy"})
    agent = _gateway_agent(original)

    with pytest.raises(GatewayRPCError) as exc_info:
        await agent.new_session(cwd=str(tmp_path), mcp_servers=[])

    assert exc_info.value is original
