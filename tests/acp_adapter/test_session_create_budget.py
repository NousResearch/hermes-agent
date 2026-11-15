"""An ACP session survives a slow editor MCP start: the calls that start the editor's servers get a
budget that a cold npx/uvx launch on a loaded machine fits in (#155773)."""
import pytest

from acp_adapter.gateway_server import SESSION_CREATE_RPC_TIMEOUT
from hermes_cli.gateway_client import DEFAULT_RPC_TIMEOUT
from tests.acp_adapter.test_gateway_launch_flags import _agent


@pytest.mark.asyncio
async def test_session_create_waits_past_the_default_rpc_budget(tmp_path):
    agent = _agent([])
    fake, budgets = agent._gateway.rpc.side_effect, {}

    async def rpc(method, _timeout=None, **params):
        budgets[method] = _timeout
        return await fake(method, **params)

    agent._gateway.rpc.side_effect = rpc
    await agent.new_session(cwd=str(tmp_path))
    assert budgets['session.create'] == SESSION_CREATE_RPC_TIMEOUT
    assert SESSION_CREATE_RPC_TIMEOUT > DEFAULT_RPC_TIMEOUT
