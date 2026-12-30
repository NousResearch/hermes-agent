"""Terminal ACP responses describe the exact admission, not the session's latest turn."""
import asyncio
from unittest.mock import AsyncMock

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
@pytest.mark.parametrize('result,stop_reason', [
    ({'failed': True, 'error': 'cut', 'failure_reason': 'truncated', 'output_capped': True}, 'max_tokens'),
    ({'completed': False, 'final_response': 'so far', 'turn_exit_reason': 'max_iterations_reached(3/3)'},
     'max_turn_requests'),
    ({'completed': True, 'final_response': 'done'}, 'end_turn'),
])
async def test_a_turn_a_limit_cut_short_names_that_limit(result, stop_reason):
    """An editor renders the end of a prompt from ``stopReason`` alone, so a cut-off answer must not read as finished."""
    from gateway.session_results import settled_outcome
    from gateway.session_settlement_recovery import completion_payload
    row = {'admission_id': 'current', 'request_id': 'r'}
    agent = agent_with_admission()
    payload = completion_payload(row, {'outcome': settled_outcome(result)}, 'so far', {'result': result})
    await agent._project({'session_id': 's', 'type': 'message.complete', 'admission_id': 'current', 'payload': payload})
    response = await agent.prompt([TextContentBlock(type='text', text='hello')], 's')
    assert response.stop_reason == stop_reason
    assert agent._conn.session_update.await_args.kwargs['update'].content.text == 'so far'


def test_only_the_models_own_output_cap_counts_as_one():
    """``truncated`` also stamps a dropped stream, a full context window and a loop Hermes cut itself."""
    from types import SimpleNamespace
    from agent.chat_completion_helpers import PARTIAL_STREAM_STUB_ID
    from agent.turn_truncation import _Trunc

    def capped(window_filled=None, **response):
        agent = SimpleNamespace(_persist_session=lambda *_a: None)
        fields = dict.fromkeys(_Trunc.__dataclass_fields__) | {
            'agent': agent, 'messages': [], 'response': SimpleNamespace(**response), 'window_filled': window_filled}
        return _Trunc(**fields).end_turn('text', cleanup=False).result['output_capped']
    assert capped(id='r') is True
    assert capped(id=PARTIAL_STREAM_STUB_ID) is False
    assert capped(id='r', _runaway_repetition=True) is False
    assert capped(id='r', window_filled=(100, 100)) is False


def test_a_responses_reply_that_keeps_hitting_its_cap_counts_too():
    """The Responses API continues a capped reply on its own path; the turn still ended on the output cap."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from agent.turn_truncation import continue_codex_incomplete

    def ended(reason):
        agent = MagicMock(_codex_incomplete_retries=2, _codex_reasoning_only_streak=0)
        agent._build_assistant_message.return_value = {"role": "assistant", "content": "section 3"}
        agent._interim_assistant_visible_text.side_effect = lambda row: row.get("content") or ""
        response = SimpleNamespace(status="incomplete", incomplete_details={"reason": reason})
        return continue_codex_incomplete(
            agent, SimpleNamespace(content="section 3", tool_calls=None), "incomplete", messages=[],
            conversation_history=[], api_call_count=3, response=response)
    assert ended("max_output_tokens")["output_capped"] is True
    assert ended("other")["output_capped"] is False
