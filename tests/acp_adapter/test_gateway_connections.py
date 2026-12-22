"""Connection consent over an ACP stream, with the gateway's real operation and answer fold."""
import asyncio
import socket

import acp
import pytest
from acp.agent import AgentSideConnection
from acp.schema import AllowedOutcome, DeniedOutcome, RequestPermissionResponse

from acp_adapter.gateway_server import GatewayACPAgent
from gateway.session_connections import _request, _respond, _view
from tools.connectors.operation import ConnectionOperation, Target


class Owner:
    def __init__(self, operation):
        self.operation = operation
        self.answers = []

    async def rpc(self, method, **params):
        request, answer = _request(method, params)
        assert request.owner.session_id == 's' and request.op_id == self.operation.op_id
        if method == 'connectors.operation.status':
            return _view(self.operation)
        assert method == 'connection.respond'
        self.answers.append(answer)
        return _respond(self.operation, answer)


class Editor:
    def __init__(self, choices):
        self.choices = iter(choices)
        self.cards = []

    async def request_permission(self, session_id, tool_call, options, **kwargs):
        self.cards.append(tool_call)
        choice = next(self.choices)
        outcome = (AllowedOutcome(outcome='selected', option_id=choice) if choice
                   else DeniedOutcome(outcome='cancelled'))
        return RequestPermissionResponse(outcome=outcome)

    async def session_update(self, **kwargs):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize('choice', ['deny', None])
async def test_install_declined_over_acp(choice):
    operation = ConnectionOperation([Target('demo', 'mcp', 'install',
        launch={'kind': 'stdio', 'target': 'echo demo'})], session_key='s')
    editor = Editor([choice])
    agent = GatewayACPAgent()
    agent._snapshots['s'] = {}
    agent._gateway = Owner(operation)
    left, right = socket.socketpair()
    reader, writer = await asyncio.open_connection(sock=left)
    peer_reader, peer_writer = await asyncio.open_connection(sock=right)
    server = AgentSideConnection(agent, writer, reader)
    client = acp.connect_to_agent(editor, peer_writer, peer_reader)
    try:
        event = {'type': 'connection.request', 'session_id': 's', 'payload': operation.request_payload()}
        await agent._project(event)
        await agent._project(event)
        await asyncio.gather(*agent._permissions.values())
        assert len(editor.cards) == 1
        assert 'demo' in editor.cards[0].title and 'echo demo' in str(editor.cards[0].raw_input)
        assert operation.settled and operation.target('demo').state.value == 'skipped'
    finally:
        await client.close()
        await server.close()


@pytest.mark.asyncio
async def test_resume_approves_only_the_selected_install(monkeypatch):
    from tools.connectors import mcp
    from tools.connectors.mcp_ops import McpInstallOutcome, McpInstallPlan

    launch = {'kind': 'stdio', 'target': 'echo demo'}
    rows = [Target(name, 'mcp', 'install', launch=launch) for name in ('first', 'second', 'private')]
    rows[-1].required_env = [{'name': 'TOKEN', 'prompt': 'private prompt', 'required': True}]
    operation = ConnectionOperation(rows, session_key='s')
    installed = []

    class Backend:
        def install(self, name, cfg, submitted):
            installed.append(name)
            return McpInstallOutcome((), registered=False, registration_error='offline')

    plans = {row.name: McpInstallPlan(row.name, {}, launch, (), False, None, False) for row in rows}
    runner = mcp._Runner('install', Backend(), plans=plans)
    monkeypatch.setattr(mcp, '_record_agent_install', lambda *args: None)
    runner.prepare(operation)
    try:
        agent = GatewayACPAgent()
        agent._conn = Editor(['deny', 'allow_once'])
        gateway = Owner(operation)
        await agent._adopt('s', {'pending_connection': operation.request_payload()}, client=gateway)
        await asyncio.gather(*agent._permissions.values())
        assert len(agent._conn.cards) == 2 and 'private prompt' not in str(agent._conn.cards)
        assert installed == ['second']
        assert [row.state.value for row in rows] == ['skipped', 'connected', 'skipped']
        assert operation.settled
    finally:
        runner.close()


@pytest.mark.asyncio
async def test_remote_settlement_withdraws_the_card_and_replay_cannot_answer():
    from tools.connectors.contract import SettleReason

    shown = asyncio.Event()

    class WaitingEditor(Editor):
        async def request_permission(self, **kwargs):
            shown.set()
            await asyncio.Future()

    operation = ConnectionOperation([Target('demo', 'mcp', 'install',
        launch={'kind': 'stdio', 'target': 'echo demo'})], session_key='s')
    agent = GatewayACPAgent()
    agent._gateway, agent._conn = Owner(operation), WaitingEditor([])
    agent._snapshots['s'] = {}
    event = {'type': 'connection.request', 'session_id': 's', 'payload': operation.request_payload()}
    await agent._project(event)
    task, = agent._permissions.values()
    await shown.wait()
    operation.settle(SettleReason.interrupt)
    await agent._project({'type': 'connection.update', 'session_id': 's', 'payload': _view(operation)})
    with pytest.raises(asyncio.CancelledError):
        await task
    agent._conn = Editor(['allow_once'])
    await agent._project(event)
    await asyncio.gather(*agent._permissions.values())
    assert agent._conn.cards == [] and agent._gateway.answers == []


@pytest.mark.asyncio
async def test_changed_row_cannot_turn_an_install_approval_into_a_retry():
    from tools.connectors.contract import Actor, TargetState

    operation = ConnectionOperation([Target('demo', 'mcp', 'install',
        launch={'kind': 'stdio', 'target': 'echo demo'})], session_key='s')

    class RacingEditor(Editor):
        async def request_permission(self, **kwargs):
            operation.transition('demo', TargetState.failed, Actor.backend_watcher)
            return await super().request_permission(**kwargs)

    agent = GatewayACPAgent()
    agent._gateway, agent._conn = Owner(operation), RacingEditor(['allow_once'])
    await agent._adopt('s', {'pending_connection': operation.request_payload()})
    await asyncio.gather(*agent._permissions.values())
    assert len(agent._conn.cards) == 1 and operation.settled
    assert agent._gateway.answers[0].targets == []


@pytest.mark.asyncio
async def test_browser_authorization_releases_the_wait_without_sending_the_link():
    operation = ConnectionOperation([Target('demo', 'connector', 'connect',
        connect_url='https://example.org/authorize')], session_key='s')
    agent = GatewayACPAgent()
    agent._gateway, agent._conn = Owner(operation), Editor([])
    await agent._adopt('s', {'pending_connection': operation.request_payload()})
    await asyncio.gather(*agent._permissions.values())
    assert not agent._conn.cards and operation.settled
