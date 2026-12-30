"""An ACP session survives a slow editor MCP start: the calls that start the editor's servers get a
budget that a cold npx/uvx launch on a loaded machine fits in (#155773)."""
from unittest.mock import AsyncMock

from acp.schema import McpServerStdio
import pytest

from acp_adapter.gateway_server import EDITOR_MCP_RPC_TIMEOUT, GatewayACPAgent
from hermes_cli.gateway_client import DEFAULT_RPC_TIMEOUT, GatewayRPCError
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
    assert budgets['session.create'] == EDITOR_MCP_RPC_TIMEOUT
    assert EDITOR_MCP_RPC_TIMEOUT > DEFAULT_RPC_TIMEOUT


@pytest.mark.asyncio
async def test_changed_servers_on_load_and_a_fork_get_the_same_budget(tmp_path):
    """Both start the servers inside ``session.mutate``; every other call keeps the short default."""
    budgets, bound = {}, []

    async def rpc(method, _timeout=None, **params):
        name = params.get('operation', method)
        if _timeout != 10:  # the best-effort display flag's own budget
            budgets[name] = _timeout
        if method == 'runtime.describe':
            return {'capabilities': ['acp-session-mcp-v1']}
        if method == 'session.info':
            return {'cwd': str(tmp_path)}
        if name == 'editor_mcp':
            bound.append(params['payload'])
        if method == 'session.resume' and 'editor' in params and not bound:
            raise GatewayRPCError('acp_mcp_policy_conflict')
        if name == 'branch':
            return {'branched_session_id': 'child'}
        return {'revision': 1, 'execution_generation': 1, 'messages': [], 'info': {'cwd': str(tmp_path)}}

    agent = GatewayACPAgent()
    agent._gateway = AsyncMock()
    agent._gateway.rpc.side_effect = rpc
    agent._session_fields = AsyncMock(return_value={})
    await agent.load_session(str(tmp_path), 's', [McpServerStdio(name='tools', command='npx', args=[], env=[])])
    await agent.fork_session(str(tmp_path), 's')
    assert bound
    assert {name for name, budget in budgets.items() if budget} == {'editor_mcp', 'branch'}
    assert budgets['editor_mcp'] == budgets['branch'] == EDITOR_MCP_RPC_TIMEOUT
