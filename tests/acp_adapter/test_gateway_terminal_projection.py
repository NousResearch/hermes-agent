"""Terminal ACP responses describe the exact admission, not the session's latest turn."""
import asyncio
import json
from unittest.mock import AsyncMock

import acp
import pytest
from acp.schema import TextContentBlock

from acp_adapter.gateway_server import GatewayACPAgent
from hermes_cli.gateway_client import GatewayClientError


def agent_with_admission():
    agent = GatewayACPAgent()
    agent._snapshots['s'] = {}
    agent._gateway = AsyncMock()
    agent._gateway.rpc.return_value = {'admission_id': 'current'}
    agent._conn = AsyncMock()
    return agent


async def complete(agent, admission_id, outcome, text):
    await agent._project({'session_id': 's', 'type': 'message.complete',
                          'admission_id': admission_id,
                          'payload': {'outcome': outcome, 'text': text}})


@pytest.mark.asyncio
@pytest.mark.parametrize('text,visible', [
    ('Operation interrupted: waiting for model response (0.3s elapsed).', ''),
    ('Partial answer', 'Partial answer'),
])
async def test_cancelled_admission_suppresses_only_interrupt_metadata(text, visible):
    agent = agent_with_admission()
    await complete(agent, 'other', 'completed', '')
    task = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='hello')], 's'))
    await asyncio.sleep(0)
    assert not task.done()
    await complete(agent, 'current', 'cancelled', text)
    response = await asyncio.wait_for(task, 2)
    assert response.stop_reason == 'cancelled'
    emitted = ''.join(call.kwargs['update'].content.text
                      for call in agent._conn.session_update.await_args_list)
    assert emitted == visible
    assert 'other' in agent._terminals and 'current' not in agent._terminals


@pytest.mark.asyncio
async def test_refused_reattach_after_a_replay_gap_still_fails_the_pump():
    """A gap re-attaches that session (test_gateway_replay_gap); a refused re-attach ends the wait as
    before: the pump fails, the next call redials."""
    from hermes_cli.gateway_client import GatewayRPCError
    agent = agent_with_admission()
    agent._snapshots['s'] = {'replay_epoch': 'e', 'last_sequence': 9}
    agent._gateway.events = asyncio.Queue()
    agent._gateway.events.put_nowait({'method': 'event', 'params': {
        'session_id': 's', 'type': 'session.replay_gap', 'payload': {'reason': 'subscriber_overflow'}}})
    agent._gateway.rpc.side_effect = GatewayRPCError('not_found')
    await asyncio.wait_for(agent._events(), 2)
    assert isinstance(agent._failure, GatewayRPCError) and str(agent._failure) == 'not_found'


@pytest.mark.asyncio
async def test_failed_admission_raises_without_poisoning_the_next_success():
    agent = agent_with_admission()
    await complete(agent, 'current', 'failed', 'The admitted turn failed.')
    with pytest.raises(GatewayClientError, match='admitted_turn_failed'):
        await agent.prompt([TextContentBlock(type='text', text='hello')], 's')
    assert 'current' not in agent._terminals
    await complete(agent, 'current', 'completed', 'Operation interrupted: quoted model text')
    response = await agent.prompt([TextContentBlock(type='text', text='retry')], 's')
    assert response.stop_reason == 'end_turn'
    assert agent._conn.session_update.await_args.kwargs['update'].content.text == (
        'Operation interrupted: quoted model text')


@pytest.mark.asyncio
async def test_failed_turn_error_names_the_turns_failure():
    """A failed turn's ACP error carries its ``error_surface`` beside ``details``: an editor can tell
    what failed without parsing the reply text."""
    agent = agent_with_admission()
    surface = {'layer': 'auth', 'code': 'auth', 'retryable': False}
    await agent._project({'session_id': 's', 'type': 'message.complete', 'admission_id': 'current', 'payload': {
        'outcome': 'failed', 'text': 'The key was rejected.', 'error_surface': surface}})
    with pytest.raises(GatewayClientError) as raised:
        await agent.prompt([TextContentBlock(type='text', text='hello')], 's')
    assert json.loads(str(raised.value)) == {'details': 'admitted_turn_failed', 'error_surface': surface}


@pytest.mark.asyncio
@pytest.mark.parametrize('surface,resets', [
    ({'layer': 'billing', 'code': 'billing'}, {}),
    ({'layer': 'provider', 'code': 'rate_limit', 'resets_at': 1893456000.0}, {'resetsAt': '2030-01-01T00:00:00+00:00'}),
    # After a tool ran: no retry is offered at the reset, and it is still a quota error.
    ({'layer': 'provider', 'code': 'rate_limit', 'quota_resets_at': 1893456000.0}, {'resetsAt': '2030-01-01T00:00:00+00:00'}),
])
async def test_a_spent_quota_is_the_protocols_quota_error(surface, resets):
    """Editors show ACP's -32003 as a usage limit with its reset time, not as an internal error."""
    agent = agent_with_admission()
    await agent._project({'session_id': 's', 'type': 'message.complete', 'admission_id': 'current', 'payload': {
        'outcome': 'failed', 'text': 'Out of credits.\n\nAdd some.', 'error_surface': surface}})
    with pytest.raises(acp.RequestError) as raised:
        await agent.prompt([TextContentBlock(type='text', text='hello')], 's')
    assert (raised.value.code, str(raised.value)) == (-32003, 'Out of credits.')
    assert raised.value.data == {'details': 'admitted_turn_failed', 'error_surface': surface, **resets}


def test_the_reset_time_survives_a_turn_that_ran_a_tool():
    from agent.error_surface import build_error_surface_from_result
    surface = build_error_surface_from_result({'error': '429', 'failure_reason': 'rate_limit',
                                               'failure_resets_at': 1893456000, 'tools_may_have_run': True})
    assert (surface['retryable'], surface.get('resets_at'), surface['quota_resets_at']) == (False, None, 1893456000.0)
