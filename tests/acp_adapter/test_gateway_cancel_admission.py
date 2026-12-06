"""ACP cancels only its own admission and retains text that never ran (#158471)."""
import asyncio
from unittest.mock import AsyncMock

import pytest
from acp.schema import TextContentBlock

from acp_adapter.gateway_server import GatewayACPAgent
from hermes_cli.gateway_client import GatewayClientError


def agent_with_queued_prompt():
    agent = GatewayACPAgent()
    # Another viewer's turn is executing under generation 7 when we are queued.
    agent._snapshots['s'] = {'execution_generation': 7}
    agent._gateway = AsyncMock()
    agent._conn = AsyncMock()
    return agent


async def queued(agent):
    agent._gateway.rpc.return_value = {'admission_id': 'ours'}
    task = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='hello')], 's'))
    await asyncio.sleep(0)
    assert not task.done()
    agent._gateway.rpc.reset_mock()
    return task


async def settle(agent, task, outcome):
    await agent._project({'session_id': 's', 'type': 'message.complete', 'admission_id': 'ours',
                          'payload': {'outcome': outcome, 'text': ''}})
    return await asyncio.wait_for(task, 2)


@pytest.mark.asyncio
async def test_cancel_targets_queued_acp_admission_not_the_running_generation():
    agent = agent_with_queued_prompt()
    task = await queued(agent)
    agent._gateway.rpc.return_value = {'admission_id': 'ours', 'status': 'terminal', 'outcome': 'cancelled'}
    await agent.cancel('s')
    methods = [call.args[0] for call in agent._gateway.rpc.await_args_list]
    assert methods == ['prompt.cancel']
    assert agent._gateway.rpc.await_args.kwargs == {'session_id': 's', 'admission_id': 'ours'}
    assert (await settle(agent, task, 'cancelled')).stop_reason == 'cancelled'


@pytest.mark.asyncio
async def test_cancel_interrupts_only_when_our_admission_is_the_one_running():
    agent = agent_with_queued_prompt()
    task = await queued(agent)

    async def rpc(method, **params):
        if method == 'prompt.cancel':
            raise GatewayClientError('stale_generation')
        if method == 'prompt.receipt':
            return {'admission_id': 'ours', 'status': 'started', 'execution_generation': 8}
        return {}
    agent._gateway.rpc.side_effect = rpc
    await agent.cancel('s')
    calls = {call.args[0]: call.kwargs for call in agent._gateway.rpc.await_args_list}
    assert calls['session.interrupt'] == {'session_id': 's', 'execution_generation': 8}
    assert (await settle(agent, task, 'cancelled')).stop_reason == 'cancelled'


@pytest.mark.asyncio
async def test_cancel_during_submit_is_applied_when_admission_id_arrives():
    agent = agent_with_queued_prompt()
    submit_started = asyncio.Event()
    release_submit = asyncio.Event()
    calls = []

    async def rpc(method, **params):
        calls.append((method, params))
        if method == 'prompt.submit':
            submit_started.set()
            await release_submit.wait()
            return {'admission_id': 'ours'}
        if method == 'prompt.cancel':
            return {'admission_id': 'ours', 'status': 'terminal', 'outcome': 'cancelled'}
        return {}

    agent._gateway.rpc.side_effect = rpc
    task = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='hello')], 's'))
    await asyncio.wait_for(submit_started.wait(), 2)
    await agent.cancel('s')
    assert [method for method, _ in calls] == ['prompt.submit']

    release_submit.set()
    for _ in range(20):
        if any(method == 'prompt.cancel' for method, _ in calls):
            break
        await asyncio.sleep(0)
    assert ('prompt.cancel', {'session_id': 's', 'admission_id': 'ours'}) in calls
    assert (await settle(agent, task, 'cancelled')).stop_reason == 'cancelled'


@pytest.mark.asyncio
@pytest.mark.parametrize('deferred', [False, True], ids=['queued', 'awaiting-submit-ack'])
async def test_stop_and_send_keeps_queued_prompt_text_once(deferred):
    agent = agent_with_queued_prompt()
    submit_sent, release_submit = asyncio.Event(), asyncio.Event()
    cancel_sent, release_cancel = asyncio.Event(), asyncio.Event()
    follow_up_started = asyncio.Event()
    submitted = []

    async def rpc(method, **params):
        if method == 'prompt.cancel':
            assert params['admission_id'] == 'ours'
            # The completion can reach ACP before the cancel receipt does.
            await agent._project({'session_id': 's', 'type': 'message.complete',
                                  'admission_id': 'ours', 'payload': {'outcome': 'cancelled'}})
            cancel_sent.set()
            await release_cancel.wait()
            return {'admission_id': 'ours', 'status': 'terminal', 'outcome': 'cancelled',
                    'execution_generation': None}
        assert method == 'prompt.submit'
        submitted.append(params['text'])
        if len(submitted) == 1:
            submit_sent.set()
            if deferred:
                await release_submit.wait()
            return {'admission_id': 'ours', 'status': 'queued'}
        admission_id = params['input_id']
        await agent._project({'session_id': 's', 'type': 'message.complete', 'admission_id': admission_id,
                              'payload': {'outcome': 'completed'}})
        return {'admission_id': admission_id, 'status': 'queued'}

    async def send(text):
        return await agent.prompt([TextContentBlock(type='text', text=text)], 's')

    async def follow_up():
        follow_up_started.set()
        return await send('actually, use blue')

    agent._gateway.rpc.side_effect = rpc
    first = asyncio.create_task(send('draw a square'))
    await asyncio.wait_for(submit_sent.wait(), 2)
    cancel = asyncio.create_task(agent.cancel('s'))
    if deferred:
        await asyncio.wait_for(cancel, 2)  # notification arrives before prompt.submit returns
    else:
        await asyncio.wait_for(cancel_sent.wait(), 2)
        assert (await asyncio.wait_for(first, 2)).stop_reason == 'cancelled'
    second = asyncio.create_task(follow_up())
    await asyncio.wait_for(follow_up_started.wait(), 2)
    release_submit.set()
    await asyncio.wait_for(cancel_sent.wait(), 2)
    release_cancel.set()
    await asyncio.wait_for(cancel, 2)
    assert (await asyncio.wait_for(first, 2)).stop_reason == 'cancelled'
    assert (await asyncio.wait_for(second, 2)).stop_reason == 'end_turn'
    assert (await asyncio.wait_for(send('now draw a circle'), 2)).stop_reason == 'end_turn'
    assert submitted == ['draw a square', 'draw a square\n\nUser correction/guidance after interrupt: '
                                         'actually, use blue', 'now draw a circle']


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['idle-steer-retry', 'reset', 'already-started'])
async def test_only_unstarted_text_is_carried_into_a_follow_up_in_the_same_conversation(case):
    agent = agent_with_queued_prompt()
    original = await queued(agent)
    submitted = []
    snapshot = {'revision': 1, 'execution_generation': 8}

    async def rpc(method, **params):
        if method == 'prompt.cancel':
            return {'admission_id': 'ours', 'status': 'terminal', 'outcome': 'cancelled',
                    'execution_generation': 8 if case == 'already-started' else None}
        if method == 'session.resume':
            return snapshot
        if method == 'session.mutate':
            assert params['operation'] == 'reset'
            return {'status': 'applied'}
        if method == 'session.stats':
            return {}
        assert method == 'prompt.submit'
        admission_id = params['input_id']
        submitted.append((admission_id, params['text']))
        if case == 'idle-steer-retry' and len(submitted) == 2:
            raise GatewayClientError('submit ack lost')
        await agent._project({'session_id': 's', 'type': 'message.complete', 'admission_id': admission_id,
                              'payload': {'outcome': 'completed'}})
        return {'admission_id': admission_id, 'status': 'queued'}

    async def send(text):
        return await asyncio.wait_for(agent.prompt([TextContentBlock(type='text', text=text)], 's'), 2)

    agent._gateway.rpc.side_effect = rpc
    await agent.cancel('s')
    assert (await settle(agent, original, 'cancelled')).stop_reason == 'cancelled'

    if case == 'idle-steer-retry':
        await send('/help')
        await send('/queue unrelated work')
        with pytest.raises(GatewayClientError, match='submit ack lost'):
            await send('/steer follow-up')
        await send('/steer follow-up')
        assert [text for _, text in submitted[:2]] == [
            'unrelated work', 'hello\n\nUser correction/guidance after interrupt: follow-up',
        ]
        assert submitted[1] == submitted[2]  # exact payload and input id across the lost ack
    else:
        if case == 'reset':
            await send('/reset')
        await send('follow-up')
        assert [text for _, text in submitted] == ['follow-up']


@pytest.mark.asyncio
async def test_cancel_without_an_acp_prompt_leaves_other_surfaces_turn_alone():
    agent = agent_with_queued_prompt()
    await agent.cancel('s')
    agent._gateway.rpc.assert_not_awaited()

@pytest.mark.asyncio
async def test_deferred_cancel_failure_cleans_mapping_before_next_submit():
    agent = agent_with_queued_prompt()
    first_started = asyncio.Event()
    first_release = asyncio.Event()
    second_started = asyncio.Event()
    second_release = asyncio.Event()
    calls = []
    submits = 0

    async def rpc(method, **params):
        nonlocal submits
        calls.append((method, params))
        if method == 'prompt.submit':
            submits += 1
            if submits == 1:
                first_started.set()
                await first_release.wait()
                return {'admission_id': 'first'}
            second_started.set()
            await second_release.wait()
            return {'admission_id': 'second'}
        if method == 'prompt.cancel':
            if params['admission_id'] == 'first':
                raise GatewayClientError('cancel_failed')
            return {'admission_id': 'second', 'status': 'terminal', 'outcome': 'cancelled'}
        return {}

    agent._gateway.rpc.side_effect = rpc

    first = asyncio.create_task(
        agent.prompt([TextContentBlock(type='text', text='first')], 's'))
    await asyncio.wait_for(first_started.wait(), 2)
    await agent.cancel('s')
    first_release.set()
    with pytest.raises(GatewayClientError, match='cancel_failed'):
        await asyncio.wait_for(first, 2)
    assert 's' not in agent._admissions

    second = asyncio.create_task(
        agent.prompt([TextContentBlock(type='text', text='second')], 's'))
    await asyncio.wait_for(second_started.wait(), 2)
    await agent.cancel('s')
    second_release.set()

    for _ in range(20):
        if any(method == 'prompt.cancel' and params.get('admission_id') == 'second'
               for method, params in calls):
            break
        await asyncio.sleep(0)

    cancelled = [params['admission_id'] for method, params in calls if method == 'prompt.cancel']
    assert cancelled == ['first', 'second']

    # The target assertion is the contract under test. Retire the synthetic
    # second prompt explicitly rather than manufacturing a terminal event.
    second.cancel()
    with pytest.raises(asyncio.CancelledError):
        await second
    assert 's' not in agent._admissions


@pytest.mark.asyncio
async def test_interrupt_completion_race_rechecks_exact_admission():
    agent = agent_with_queued_prompt()
    receipts = iter([
        {'admission_id': 'ours', 'status': 'started', 'execution_generation': 8},
        {'admission_id': 'ours', 'status': 'terminal', 'outcome': 'completed',
         'execution_generation': 8},
    ])
    calls = []

    async def rpc(method, **params):
        calls.append((method, params))
        if method == 'prompt.cancel':
            raise GatewayClientError('stale_generation')
        if method == 'prompt.receipt':
            return next(receipts)
        if method == 'session.interrupt':
            raise GatewayClientError('stale_generation')
        return {}

    agent._gateway.rpc.side_effect = rpc
    await agent._cancel_admission('s', 'ours')

    assert calls == [
        ('prompt.cancel', {'session_id': 's', 'admission_id': 'ours'}),
        ('prompt.receipt', {'session_id': 's', 'admission_id': 'ours'}),
        ('session.interrupt', {'session_id': 's', 'execution_generation': 8}),
        ('prompt.receipt', {'session_id': 's', 'admission_id': 'ours'}),
    ]
