"""A prompt the owner batched into another admission's turn ends with that turn.

The owner joins a queued background result and the prompt behind it into one execution, stamped with
the first row's admission. Its one ``message.complete`` must also end the waits of the other rows.
"""
import asyncio
from unittest.mock import AsyncMock

import pytest
from acp.schema import TextContentBlock

from acp_adapter.gateway_server import GatewayACPAgent
from gateway.session_queue_batch import compile_claim
from gateway.session_settlement_recovery import completion_payload


def _row(admission_id, seq, text, *, result=False):
    payload = {'text': text}
    if result:
        payload['local_automation_v1'] = {'identity': admission_id}
    return {'admission_id': admission_id, 'request_id': admission_id, 'seq': seq, 'status': 'queued',
            'principal_id': 'automation' if result else 'human', 'payload': payload}


def _completion(*rows, outcome='completed', text='All done'):
    claim = compile_claim(rows[0], list(rows) if len(rows) > 1 else [])
    payload = completion_payload(claim, {'outcome': outcome}, text, {'result': {}})
    return {'session_id': 's', 'type': 'message.complete', 'admission_id': claim['admission_id'], 'payload': payload}


def _agent(*admissions):
    agent = GatewayACPAgent()
    agent._snapshots['s'] = {}
    agent._gateway = AsyncMock()
    agent._gateway.rpc.side_effect = [{'admission_id': a, 'status': 'queued'} for a in admissions]
    agent._conn = AsyncMock()
    return agent


async def _submitted(agent, count=1):
    tasks = []
    for n in range(count):
        tasks.append(asyncio.create_task(agent.prompt([TextContentBlock(type='text', text=f'hello {n}')], 's')))
        async with asyncio.timeout(2):
            while len(agent._inflight) <= n:
                await asyncio.sleep(0)
    return tasks


def _shown(agent):
    return [call.kwargs['update'].content.text for call in agent._conn.session_update.await_args_list]


RESULT, MINE = _row('bg', 1, 'process done', result=True), _row('mine', 2, 'hello')


@pytest.mark.asyncio
@pytest.mark.parametrize(('outcome', 'stop_reason'), [('completed', 'end_turn'), ('interrupted', 'cancelled')])
async def test_a_prompt_batched_behind_a_background_result_ends_with_that_turn(outcome, stop_reason):
    agent = _agent('mine')
    [prompt] = await _submitted(agent)
    await agent._project(_completion(RESULT, MINE, outcome=outcome))
    assert (await asyncio.wait_for(prompt, 2)).stop_reason == stop_reason
    assert _shown(agent) == ['All done']


@pytest.mark.asyncio
async def test_every_prompt_of_one_batch_ends_and_the_reply_is_shown_once():
    agent = _agent('mine', 'second')
    prompts = await _submitted(agent, 2)
    await agent._project(_completion(RESULT, MINE, _row('second', 3, 'and this')))
    assert [r.stop_reason for r in await asyncio.wait_for(asyncio.gather(*prompts), 2)] == ['end_turn'] * 2
    assert _shown(agent) == ['All done']


@pytest.mark.asyncio
async def test_a_completion_that_lands_before_the_submit_ack_still_ends_the_prompt():
    agent = _agent('mine')
    await agent._project(_completion(RESULT, MINE))
    [prompt] = [asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='hello')], 's'))]
    assert (await asyncio.wait_for(prompt, 2)).stop_reason == 'end_turn'


@pytest.mark.asyncio
async def test_a_follower_ends_when_a_retry_already_showed_the_first_rows_reply():
    agent = _agent('mine')
    [prompt] = await _submitted(agent)
    agent._receipted['first'] = None
    await agent._project(_completion(_row('first', 1, 'hi'), MINE))
    assert (await asyncio.wait_for(prompt, 2)).stop_reason == 'end_turn'
    assert _shown(agent) == []


@pytest.mark.asyncio
async def test_a_prompt_still_queued_behind_the_turn_keeps_waiting():
    agent = _agent('later')
    [prompt] = await _submitted(agent)
    await agent._project(_completion(RESULT, MINE))
    for _ in range(20):  # every wakeup that completion caused has run
        await asyncio.sleep(0)
    assert not prompt.done()
    await agent._project(_completion(_row('later', 3, 'hello')))
    assert (await asyncio.wait_for(prompt, 2)).stop_reason == 'end_turn'


def test_a_turn_that_ran_alone_names_no_other_admission():
    assert 'batch_admission_ids' not in _completion(MINE)['payload']
