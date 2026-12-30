"""session/cancel cancels the ACP-owned admission, never another surface's running turn."""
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


async def settle(agent, task, outcome, admission_id='ours'):
    await agent._project({'session_id': 's', 'type': 'message.complete', 'admission_id': admission_id,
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
    assert agent._gateway.rpc.await_args.kwargs == {'session_id': 's', 'admission_ids': ['ours']}
    assert (await settle(agent, task, 'cancelled')).stop_reason == 'cancelled'


@pytest.mark.asyncio
async def test_cancel_fails_closed_on_stale_generation_without_escalating_to_interrupt():
    from hermes_cli.gateway_client import GatewayRPCError

    agent = agent_with_queued_prompt()
    task = await queued(agent)

    async def rpc(method, **params):
        if method == 'prompt.cancel':
            if 'admission_ids' in params:
                raise GatewayRPCError('invalid_params')
            raise GatewayClientError('stale_generation')
        return {}
    agent._gateway.rpc.side_effect = rpc
    await agent.cancel('s')
    methods = [call.args[0] for call in agent._gateway.rpc.await_args_list]
    assert 'session.interrupt' not in methods
    assert (await settle(agent, task, 'cancelled')).stop_reason == 'cancelled'


@pytest.mark.asyncio
async def test_cancel_during_submit_cancels_inflight_input_id_immediately():
    agent = agent_with_queued_prompt()
    submit_started = asyncio.Event()
    release_submit = asyncio.Event()
    calls = []
    submitted_input_id = None

    async def rpc(method, **params):
        nonlocal submitted_input_id
        calls.append((method, params))
        if method == 'prompt.submit':
            submitted_input_id = params['input_id']
            submit_started.set()
            await release_submit.wait()
            return {'admission_id': '', 'status': 'terminal', 'outcome': 'cancelled'}
        if method == 'prompt.cancel':
            return {'admission_id': '', 'status': 'terminal', 'outcome': 'cancelled'}
        return {}

    agent._gateway.rpc.side_effect = rpc
    task = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='hello')], 's'))
    await asyncio.wait_for(submit_started.wait(), 2)
    await agent.cancel('s')
    assert ('prompt.cancel', {'session_id': 's', 'input_ids': [submitted_input_id]}) in calls

    release_submit.set()
    assert (await asyncio.wait_for(task, 2)).stop_reason == 'cancelled'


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
    input_ids = []

    async def rpc(method, **params):
        nonlocal submits
        calls.append((method, params))
        if method == 'prompt.submit':
            submits += 1
            input_ids.append(params['input_id'])
            if submits == 1:
                first_started.set()
                await first_release.wait()
                return {'admission_id': 'first'}
            second_started.set()
            await second_release.wait()
            return {'admission_id': 'second'}
        if method == 'prompt.cancel':
            if (
                params.get('admission_id') == 'first'
                or input_ids[0] in (params.get('input_ids') or ())
            ):
                raise GatewayClientError('cancel_failed')
            return {'admission_id': 'second', 'status': 'terminal', 'outcome': 'cancelled'}
        return {}

    agent._gateway.rpc.side_effect = rpc

    first = asyncio.create_task(
        agent.prompt([TextContentBlock(type='text', text='first')], 's'))
    await asyncio.wait_for(first_started.wait(), 2)
    with pytest.raises(GatewayClientError, match='cancel_failed'):
        await agent.cancel('s')
    first_release.set()
    assert (await settle(agent, first, 'cancelled', admission_id='first')).stop_reason == 'cancelled'
    assert 's' not in agent._admissions

    second = asyncio.create_task(
        agent.prompt([TextContentBlock(type='text', text='second')], 's'))
    await asyncio.wait_for(second_started.wait(), 2)
    await agent.cancel('s')
    second_release.set()
    assert (await settle(agent, second, 'cancelled', admission_id='second')).stop_reason == 'cancelled'

    cancelled_inputs = [
        iid for method, params in calls
        if method == 'prompt.cancel'
        for iid in (params.get('input_ids') or ())
    ]
    assert cancelled_inputs == input_ids
    assert 's' not in agent._admissions


@pytest.mark.asyncio
async def test_stale_generation_from_prompt_cancel_never_escalates_to_session_interrupt():
    agent = agent_with_queued_prompt()
    calls = []

    async def rpc(method, **params):
        calls.append((method, params))
        if method == 'prompt.cancel':
            raise GatewayClientError('stale_generation')
        return {}

    agent._gateway.rpc.side_effect = rpc
    await agent._cancel_admission('s', 'ours')

    assert calls == [
        ('prompt.cancel', {'session_id': 's', 'admission_id': 'ours'}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['queued', 'awaiting-submit-ack', 'legacy-fallback'])
async def test_stop_and_send_keeps_queued_prompt_text_once(mode):
    """Regression for #158471: Stop keeps text cancelled before execution started and attaches it
    exactly once to the next follow-up prompt (never duplicating a started turn)."""
    from hermes_cli.gateway_client import GatewayRPCError

    agent = agent_with_queued_prompt()
    sent: list[str] = []
    next_admission = iter(
        ['adm-follow-up', 'adm-after']
        if mode == 'awaiting-submit-ack'
        else ['adm-running', 'adm-queued', 'adm-follow-up', 'adm-after']
    )
    submit_started = asyncio.Event()
    release_submit = asyncio.Event()

    async def rpc(method, **params):
        if method == 'prompt.submit':
            sent.append(params['text'])
            if mode == 'awaiting-submit-ack' and params['text'] == 'queued B':
                submit_started.set()
                await release_submit.wait()
                return {'admission_id': '', 'status': 'terminal', 'outcome': 'cancelled'}
            return {'admission_id': next(next_admission)}
        if method == 'prompt.receipt':
            status = 'queued' if params['admission_id'] == 'adm-queued' else 'started'
            return {'admission_id': params['admission_id'], 'status': status}
        if method == 'prompt.cancel':
            if mode == 'legacy-fallback':
                if 'admission_ids' in params:
                    raise GatewayRPCError('invalid_params')
                aid = params['admission_id']
                if aid == 'adm-queued':
                    return {
                        'admission_id': aid, 'status': 'terminal',
                        'outcome': 'cancelled', 'execution_generation': None,
                    }
                return {
                    'admission_id': aid, 'status': 'terminal',
                    'outcome': 'interrupted', 'execution_generation': 8,
                }
            if mode == 'queued':
                # Simulate message.complete arriving before the cancel RPC reply returns.
                await agent._project({
                    'session_id': 's', 'type': 'message.complete', 'admission_id': 'adm-queued',
                    'payload': {'outcome': 'cancelled', 'text': ''},
                })
                return {
                    'admission_id': '', 'status': 'terminal', 'outcome': 'cancelled',
                    'cancelled_queued_admission_ids': ['adm-queued'],
                    'cancelled_queued_input_ids': [],
                }
            iids = list(params.get('input_ids') or ())
            return {
                'admission_id': '', 'status': 'terminal', 'outcome': 'cancelled',
                'cancelled_input_ids': iids, 'terminal_input_ids': iids,
                'cancelled_queued_admission_ids': [], 'cancelled_queued_input_ids': iids,
            }
        return {}

    agent._gateway.rpc.side_effect = rpc
    tasks = []
    if mode == 'awaiting-submit-ack':
        b_task = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='queued B')], 's'))
        await asyncio.wait_for(submit_started.wait(), 2)
        await agent.cancel('s')
        release_submit.set()
        assert (await asyncio.wait_for(b_task, 2)).stop_reason == 'cancelled'
    else:
        a_task = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='running A')], 's'))
        await asyncio.sleep(0)
        b_task = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='queued B')], 's'))
        await asyncio.sleep(0)
        tasks = [(a_task, 'adm-running', 'interrupted'), (b_task, 'adm-queued', 'cancelled')]
        await agent.cancel('s')
        for task, aid, outcome in tasks:
            await settle(agent, task, outcome, admission_id=aid)

    c_task = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='follow-up C')], 's'))
    await asyncio.sleep(0)
    await settle(agent, c_task, 'completed', admission_id='adm-follow-up')
    d_task = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='follow-up D')], 's'))
    await asyncio.sleep(0)
    await settle(agent, d_task, 'completed', admission_id='adm-after')

    expected = 'queued B\n\nUser correction/guidance after interrupt: follow-up C'
    assert sent[-2:] == [expected, 'follow-up D']


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['already-started', 'idle-steer-retry', 'reset'])
async def test_only_unstarted_text_is_carried_into_a_follow_up_in_the_same_conversation(case):
    from acp_adapter.gateway_commands import _mutate

    agent = agent_with_queued_prompt()
    sent: list[str] = []
    fail_once = case == 'idle-steer-retry'

    async def rpc(method, **params):
        nonlocal fail_once
        if method == 'prompt.submit':
            sent.append(params['text'])
            if fail_once and params['text'] != 'queued B':
                fail_once = False
                raise GatewayClientError('ack lost')
            return {'admission_id': 'adm-next' if len(sent) > 1 else 'adm-first'}
        if method == 'prompt.cancel':
            queued = [] if case == 'already-started' else ['adm-first']
            return {
                'admission_id': '', 'status': 'terminal', 'outcome': 'cancelled',
                'cancelled_queued_admission_ids': queued,
                'cancelled_queued_input_ids': [],
            }
        if method == 'session.mutate':
            return {'status': 'applied'}
        if method == 'session.resume':
            return {'subscription_id': 'sub-2', 'execution_generation': 7, 'revision': 1, 'pending': [], 'info': {}}
        return {}

    agent._gateway.rpc.side_effect = rpc
    first = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='queued B')], 's'))
    await asyncio.sleep(0)
    await agent.cancel('s')
    await settle(agent, first, 'cancelled', admission_id='adm-first')

    if case == 'reset':
        await _mutate(agent, agent._gateway, 's', 'new', '')
    if case == 'idle-steer-retry':
        with pytest.raises(GatewayClientError, match='ack lost'):
            await agent.prompt([TextContentBlock(type='text', text='/steer follow-up C')], 's')
        follow = asyncio.create_task(
            agent.prompt([TextContentBlock(type='text', text='/steer follow-up C')], 's'),
        )
        await asyncio.sleep(0)
        await settle(agent, follow, 'completed', admission_id='adm-next')
        expected = 'queued B\n\nUser correction/guidance after interrupt: follow-up C'
        assert sent == ['queued B', expected, expected]
    else:
        follow = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='follow-up C')], 's'))
        await asyncio.sleep(0)
        await settle(agent, follow, 'completed', admission_id='adm-next')
        assert sent == ['queued B', 'follow-up C']


@pytest.mark.asyncio
async def test_stop_saves_queued_text_when_ack_lands_during_cancel_rpc():
    from tests.waiting import async_wait_until

    agent = agent_with_queued_prompt()
    submit_started = asyncio.Event()
    release_submit = asyncio.Event()
    sent: list[str] = []
    submitted_iid = None

    async def rpc(method, **params):
        nonlocal submitted_iid
        if method == 'prompt.submit':
            sent.append(params['text'])
            if params['text'] == 'queued B':
                submitted_iid = params['input_id']
                submit_started.set()
                await release_submit.wait()
                return {'admission_id': 'adm-b', 'status': 'queued'}
            return {'admission_id': 'adm-follow-up'}
        if method == 'prompt.cancel':
            release_submit.set()
            await async_wait_until(
                lambda: submitted_iid in agent._input_admissions,
                timeout=2, what='B acked during cancel RPC',
            )
            return {
                'admission_id': '', 'status': 'terminal', 'outcome': 'cancelled',
                'cancelled_queued_admission_ids': ['adm-b'],
                'cancelled_queued_input_ids': [submitted_iid],
            }
        return {}

    agent._gateway.rpc.side_effect = rpc
    b_task = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='queued B')], 's'))
    await asyncio.wait_for(submit_started.wait(), 2)
    await agent.cancel('s')
    await settle(agent, b_task, 'cancelled', admission_id='adm-b')

    c_task = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='follow-up C')], 's'))
    await asyncio.sleep(0)
    await settle(agent, c_task, 'completed', admission_id='adm-follow-up')
    assert sent == ['queued B', 'queued B\n\nUser correction/guidance after interrupt: follow-up C']


@pytest.mark.asyncio
async def test_stop_preserves_multiple_cancelled_queued_prompts_in_order():
    agent = agent_with_queued_prompt()
    sent: list[str] = []
    admissions = iter(['adm-1', 'adm-2', 'adm-3'])

    async def rpc(method, **params):
        if method == 'prompt.submit':
            sent.append(params['text'])
            return {'admission_id': next(admissions)}
        if method == 'prompt.cancel':
            return {
                'admission_id': '', 'status': 'terminal', 'outcome': 'cancelled',
                'cancelled_queued_admission_ids': ['adm-2', 'adm-1'],
                'cancelled_queued_input_ids': [],
            }
        return {}

    agent._gateway.rpc.side_effect = rpc
    first = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='first')], 's'))
    await asyncio.sleep(0)
    second = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='second')], 's'))
    await asyncio.sleep(0)
    await agent.cancel('s')
    await settle(agent, first, 'cancelled', admission_id='adm-1')
    await settle(agent, second, 'cancelled', admission_id='adm-2')

    third = asyncio.create_task(agent.prompt([TextContentBlock(type='text', text='third')], 's'))
    await asyncio.sleep(0)
    await settle(agent, third, 'completed', admission_id='adm-3')
    assert sent == ['first', 'second', 'first\n\nsecond\n\nUser correction/guidance after interrupt: third']
