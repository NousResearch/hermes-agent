"""Transport projections never report a non-successful result as completion."""
import itertools
import json
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from gateway.platforms.api_server_openai_routes import _response_status
from gateway.platforms.event import ProcessingOutcome
from gateway.run_turn_runner import _persisted_turn
from gateway.session_producer_lifecycle import _executed_outcome
from gateway.session_results import prepare_result, settled_outcome


@pytest.mark.asyncio
@pytest.mark.parametrize('flag,status', [('failed', 'failed'), ('interrupted', 'cancelled')])
@pytest.mark.parametrize('stream', [False, True])
async def test_responses_terminal_result_is_not_success(flag, status, stream):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._run_agent = AsyncMock(return_value=({'final_response': 'diagnostic', flag: True,
                                                 'completed': False, 'messages': []}, {}))
    app = web.Application()
    app.router.add_post('/v1/responses', adapter._handle_responses)
    try:
        async with TestClient(TestServer(app)) as client:
            response = await client.post('/v1/responses', json={'input': 'hello', 'stream': stream})
            assert response.status == 200
            if stream:
                text = await response.text()
                assert f'event: response.{status}\n' in text
                assert 'event: response.completed\n' not in text
            else:
                assert (await response.json())['status'] == status
    finally:
        adapter._response_store.close()
        adapter._run_idempotency_store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('result,finish,code', [
    ({'turn_exit_reason': 'max_iterations_reached(2/2)'}, 'length', 'iteration_budget_exhausted'),
    ({'interrupted': True}, 'cancelled', 'agent_error'),
    *(({'turn_exit_reason': reason, 'failed': False, 'interrupted': False, 'failure_reason': 'loop_error'},
       'error', 'agent_error')
      for reason in ('redirect_restart_limit_exceeded', 'rebuilt_restart_limit_exceeded')),
    ({'completed': True}, 'stop', None),
])
async def test_chat_finish_reason_is_cancelled_only_when_interrupted(stream, result, finish, code):
    """A broker reading "cancelled" discards the answer, so it is reserved for user interrupts: a turn
    that ran out of iterations delivers its wrap-up as ``length`` with a distinct code, and one the
    loop gave up on is an ``error``."""
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._run_agent = AsyncMock(return_value=(
        {'final_response': 'wrap-up', 'completed': False, 'messages': [], **result}, {}))
    app = web.Application()
    app.router.add_post('/v1/chat/completions', adapter._handle_chat_completions)
    try:
        async with TestClient(TestServer(app)) as client:
            response = await client.post('/v1/chat/completions', json={
                'model': 'hermes', 'stream': stream, 'messages': [{'role': 'user', 'content': 'hi'}]})
            assert response.status == 200
            if stream:
                chunks = [json.loads(line[6:]) for line in (await response.text()).splitlines()
                          if line.startswith('data: {')]
                final = chunks[-1]
                content = ''.join(c['choices'][0]['delta'].get('content') or '' for c in chunks)
            else:
                final = await response.json()
                content = final['choices'][0]['message']['content']
            assert content == 'wrap-up'
            assert final['choices'][0]['finish_reason'] == finish
            assert final.get('hermes', {}).get('error_code') == code
    finally:
        adapter._response_store.close()
        adapter._run_idempotency_store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('flag,status', [('failed', 'failed'), ('interrupted', 'cancelled')])
async def test_session_chat_terminal_result_is_not_success(flag, status):
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._prepare_session_chat = AsyncMock(return_value=({'gateway_session_key': None,
        'session_id': 'owned', 'run_kwargs': {}, 'runtime_request': {}, 'user_message': 'hello',
        'lock_active': False, 'body': {}}, None))
    adapter._conversation_history_for_session = AsyncMock(return_value=[])
    adapter._run_agent = AsyncMock(return_value=({'final_response': 'diagnostic', flag: True,
                                                 'completed': False, 'messages': []}, {}))
    app = web.Application()
    app.router.add_post('/chat', adapter._handle_session_chat)
    app.router.add_post('/stream', adapter._handle_session_chat_stream)
    try:
        async with TestClient(TestServer(app)) as client:
            response = await client.post('/chat', json={})
            assert (await response.json())['status'] == status
            response = await client.post('/stream', json={})
            text = await response.text()
            assert f'event: run.{status}\n' in text
            assert 'event: run.completed\n' not in text
    finally:
        adapter._response_store.close()
        adapter._run_idempotency_store.close()


_ABSENT = object()
_FLAGS = (_ABSENT, None, False, True)


def test_every_projection_agrees_with_the_settled_outcome(monkeypatch):
    """The processing hook, the persisted-turn receipt and the Responses status each show the outcome
    settlement commits, for every combination of the flags a producer can set or leave out."""
    monkeypatch.setattr('agent.persisted_turn_receipt.persisted_turn_receipt',
                        lambda messages, index, history, final, status, **_: {'status': status})
    hooks = {'interrupted': ProcessingOutcome.CANCELLED, 'failed': ProcessingOutcome.FAILURE,
             'completed': ProcessingOutcome.SUCCESS}
    receipts = {'interrupted': 'interrupted', 'failed': 'error', 'completed': 'complete'}
    row = {'payload': {'text': 'hello'}}
    cases = 0
    for flags in itertools.product(_FLAGS, _FLAGS, (_ABSENT, False, True), _FLAGS, (_ABSENT, None, '', 'boom')):
        result = {key: value for key, value in zip(
            ('completed', 'failed', 'partial', 'interrupted', 'error'), flags, strict=True) if value is not _ABSENT}
        # Settlement stamps its verdict on the result it is given, so it gets its own copy.
        settled, _ = prepare_result(row, '', 'completed', {'result': {**result, 'messages': []}, 'usage': {}})
        # Any flag that says the turn did not finish (failed, error, partial, completed=False) fails it.
        expected = ('interrupted' if result.get('interrupted') is True
                    else 'failed' if (result.get('failed') is True or result.get('error') == 'boom'
                                      or result.get('partial') is True or result.get('completed') is False)
                    else 'completed')
        assert settled == settled_outcome(result) == expected, result
        # A caller that already knows the turn failed keeps that verdict unless the flags say otherwise.
        assert settled_outcome(result, default='failed') == ('failed' if settled == 'completed' else settled), result
        assert _executed_outcome({'result': result}) is hooks[settled], result
        assert _persisted_turn(None, [], result, None) == {'status': receipts[settled]}, result
        assert _response_status(result) == {
            'interrupted': 'cancelled', 'failed': 'failed', 'completed': 'completed'}[settled], result
        cases += 1
    assert cases == 768
