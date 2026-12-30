"""Real-SessionAuthority E2E tests for server-side input_id cancellation, pre-admission
tombstones, and ACP Stop/Close cancellation of unacked & in-flight submissions."""
import asyncio

import acp
import pytest

from hermes_cli.gateway_client import GatewayClientError
from tests.acp_adapter import test_retained_identity_retirement as base
from tests.acp_adapter.test_retained_identity_retirement import _acp, _settled
from tests.waiting import async_wait_until

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')  # symbolic profile_id: a relative home

owner = base.owner  # the shared real-authority fixture


@pytest.mark.asyncio
async def test_stop_cancels_unacked_queued_prompt_behind_other_surface(owner, tmp_path, monkeypatch):
    """Lost ack after queueing behind another surface's turn: Stop cancels ACP's queued prompt by
    ``input_id`` without interrupting the other surface's running turn."""
    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    hold, started = asyncio.Event(), asyncio.Event()
    handle, rpc = owner.authority.runner._handle_message, owner.wire.rpc

    async def slow(event):
        if event.text == 'A':
            started.set()
            await hold.wait()
        return await handle(event)

    async def wire(method, **params):
        result = await rpc(method, **params)
        if method == 'prompt.submit' and params.get('text') == 'B':
            raise GatewayClientError('ack lost')
        return result

    owner.authority.runner._handle_message = slow
    owner.wire.rpc = wire
    await rpc('prompt.submit', session_id=owner.sid, input_id='other-surface-a', text='A')
    await asyncio.wait_for(started.wait(), 5)
    try:
        with pytest.raises(GatewayClientError, match='ack lost'):
            await agent.prompt([acp.text_block('B')], owner.sid)
        await agent.cancel(owner.sid)
        hold.set()
        await _settled(owner, 2)
        assert owner.executed == ['A']
    finally:
        hold.set()
        agent._event_task.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['cancel', 'close_session'])
async def test_stop_and_close_tombstone_delayed_inflight_submit_before_interrupting_running_turn(
    owner, tmp_path, monkeypatch, action,
):
    """Reordered transport: A is running, B's ``prompt.submit`` is delayed on the wire until AFTER
    Stop/Close runs. ``prompt.cancel(input_id=B)`` tombstones B under ``mutation_lock`` before A is
    interrupted, so the delayed submit settles immediately as ``terminal/cancelled`` and B never
    queues or executes."""
    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    hold, started, sending, tombstoned = [asyncio.Event() for _ in range(4)]
    handle, rpc, interrupt = (
        owner.authority.runner._handle_message,
        owner.wire.rpc,
        owner.authority.interrupt,
    )

    async def slow(event):
        if event.text == 'A':
            started.set()
            await hold.wait()
        return await handle(event)

    async def fast(*args, **kw):
        hold.set()
        return await interrupt(*args, **kw)

    async def wire(method, **kw):
        if method == 'prompt.submit' and kw.get('text') == 'B':
            sending.set()
            await tombstoned.wait()
        result = await rpc(method, **kw)
        if method == 'prompt.cancel' and ('input_id' in kw or 'input_ids' in kw):
            tombstoned.set()
        return result

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = fast
    owner.wire.rpc = wire
    first = asyncio.create_task(agent.prompt([acp.text_block('A')], owner.sid))
    await asyncio.wait_for(started.wait(), 5)
    second = asyncio.create_task(agent.prompt([acp.text_block('B')], owner.sid))
    await asyncio.wait_for(sending.wait(), 5)
    try:
        await asyncio.wait_for(getattr(agent, action)(owner.sid), 5)
        res_b = await asyncio.wait_for(second, 5)
        assert res_b.stop_reason == 'cancelled'
        await _settled(owner, 1)
        assert owner.executed == ['A']
    finally:
        hold.set()
        tombstoned.set()
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 5)
        agent._event_task.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['cancel', 'close_session'])
async def test_stop_and_close_cancel_already_queued_inflight_prompt_before_interrupting_running_turn(
    owner, tmp_path, monkeypatch, action,
):
    """A is running, B is already queued on the authority with its ack still in flight: Stop/Close
    cancels B by ``input_id`` FIRST, then interrupts A, so A's drain never executes B."""
    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    hold, started, queued, ack = [asyncio.Event() for _ in range(4)]
    handle, rpc, interrupt = (
        owner.authority.runner._handle_message,
        owner.wire.rpc,
        owner.authority.interrupt,
    )

    async def slow(event):
        if event.text == 'A':
            started.set()
            await hold.wait()
        return await handle(event)

    async def fast(*args, **kw):
        hold.set()
        return await interrupt(*args, **kw)

    async def wire(method, **kw):
        result = await rpc(method, **kw)
        if method == 'prompt.submit' and kw.get('text') == 'B':
            assert result['status'] == 'queued'
            queued.set()
            await ack.wait()
        return result

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = fast
    owner.wire.rpc = wire
    first = asyncio.create_task(agent.prompt([acp.text_block('A')], owner.sid))
    await asyncio.wait_for(started.wait(), 5)
    second = asyncio.create_task(agent.prompt([acp.text_block('B')], owner.sid))
    await asyncio.wait_for(queued.wait(), 5)
    try:
        stop = asyncio.create_task(getattr(agent, action)(owner.sid))
        await _settled(owner, 2)
        ack.set()
        await asyncio.wait_for(stop, 5)
        assert owner.executed == ['A']
    finally:
        hold.set()
        ack.set()
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 5)
        agent._event_task.cancel()


@pytest.mark.asyncio
async def test_close_returns_once_a_prompt_that_wakes_after_it_lets_its_turn_go(owner, tmp_path, monkeypatch):
    """The turn's completion wakes Close while the prompt still lists the turn as in flight. The
    prompt drops it afterwards, and Close must hear of that instead of waiting out its 10 s limit."""
    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    hold, acked, closing, resume = [asyncio.Event() for _ in range(4)]
    handle, interrupt = owner.authority.runner._handle_message, owner.authority.interrupt
    after_ack, project, wait_for = agent._after_ack, agent._project, agent._changed.wait_for
    completed = asyncio.Event()

    async def slow(event):
        await hold.wait()
        return await handle(event)

    async def fast(*args, **kw):
        hold.set()
        return await interrupt(*args, **kw)

    async def held_after_ack(*args):
        await after_ack(*args)
        acked.set()
        await resume.wait()

    async def completion_is_last(event):
        if completed.is_set():
            return  # a later status event would wake Close by luck
        await project(event)
        if event.get('type') == 'message.complete':
            completed.set()

    async def close_is_waiting(predicate):
        closing.set()  # the prompt is still parked in held_after_ack, so this waiter is Close
        return await wait_for(predicate)

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = fast
    agent._after_ack, agent._project = held_after_ack, completion_is_last
    first = asyncio.create_task(agent.prompt([acp.text_block('A')], owner.sid))
    try:
        await asyncio.wait_for(acked.wait(), 5)
        agent._changed.wait_for = close_is_waiting
        close = asyncio.create_task(agent.close_session(owner.sid))
        await asyncio.wait_for(asyncio.gather(closing.wait(), completed.wait()), 5)
        resume.set()
        await asyncio.wait_for(close, 5)
        assert not agent._inflight
    finally:
        hold.set()
        resume.set()
        await asyncio.wait_for(asyncio.gather(first, return_exceptions=True), 5)
        agent._event_task.cancel()


@pytest.mark.asyncio
async def test_stop_cancels_acked_queued_sibling_before_interrupting_running_turn(
    owner, tmp_path, monkeypatch,
):
    """Both A (running) and B (queued) are already acked in ``_inflight``: Stop cancels B newest-
    first before interrupting A so A's drain never executes B."""
    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    hold, started = asyncio.Event(), asyncio.Event()
    handle, interrupt = owner.authority.runner._handle_message, owner.authority.interrupt

    async def slow(event):
        if event.text == 'A':
            started.set()
            await hold.wait()
        return await handle(event)

    async def fast(*args, **kw):
        hold.set()
        return await interrupt(*args, **kw)

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = fast
    first = asyncio.create_task(agent.prompt([acp.text_block('A')], owner.sid))
    await asyncio.wait_for(started.wait(), 5)
    second = asyncio.create_task(agent.prompt([acp.text_block('B')], owner.sid))
    await async_wait_until(lambda: len(agent._inflight) == 2, timeout=5, what='both acked')
    try:
        await asyncio.wait_for(agent.cancel(owner.sid), 5)
        await _settled(owner, 2)
        assert owner.executed == ['A']
    finally:
        hold.set()
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 5)
        agent._event_task.cancel()


@pytest.mark.asyncio
async def test_stop_outage_preserves_unacked_ownership_and_confirmed_cancel_retires_retry_identity(
    owner, tmp_path, monkeypatch,
):
    """When Stop fails on a transport outage, unacked ownership & retry dedup stay intact so a
    retried Stop cancels B; once Stop confirms ``terminal/cancelled``, ``_unacked`` is retired so
    sending the exact same prompt again executes as fresh work."""
    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    hold, started = asyncio.Event(), asyncio.Event()
    handle, rpc = owner.authority.runner._handle_message, owner.wire.rpc
    fail_cancel = True

    async def slow(event):
        if event.text == 'A':
            started.set()
            await hold.wait()
        return await handle(event)

    async def wire(method, **params):
        if method == 'prompt.cancel' and fail_cancel:
            raise GatewayClientError('cancel outage')
        result = await rpc(method, **params)
        if method == 'prompt.submit' and params.get('text') == 'B' and fail_cancel:
            raise GatewayClientError('ack lost')
        return result

    owner.authority.runner._handle_message = slow
    owner.wire.rpc = wire
    await rpc('prompt.submit', session_id=owner.sid, input_id='other-a', text='A')
    await asyncio.wait_for(started.wait(), 5)
    try:
        with pytest.raises(GatewayClientError, match='ack lost'):
            await agent.prompt([acp.text_block('B')], owner.sid)
        with pytest.raises(GatewayClientError, match='cancel outage'):
            await agent.cancel(owner.sid)
        assert owner.sid in agent._unacked
        assert owner.sid in agent._unacked_inputs

        fail_cancel = False
        await agent.cancel(owner.sid)
        assert owner.sid not in agent._unacked
        assert owner.sid not in agent._unacked_inputs

        hold.set()
        await _settled(owner, 2)
        assert owner.executed == ['A']

        # Sending the exact same text 'B' again must get a fresh input_id and execute.
        res = await asyncio.wait_for(agent.prompt([acp.text_block('B')], owner.sid), 5)
        assert res.stop_reason == 'end_turn'
        assert owner.executed == ['A', 'B']
    finally:
        hold.set()
        agent._event_task.cancel()


@pytest.mark.asyncio
async def test_prompt_cancel_by_input_id_validates_and_is_idempotent(owner):
    """Direct SessionControls contract: invalid ``input_id`` raises ``invalid_params``; repeated
    tombstone and delayed ``prompt.submit`` with the tombstoned ``input_id`` are idempotent and
    never execute."""
    rpc = owner.wire.rpc
    await rpc('session.resume', session_id=owner.sid)
    with pytest.raises(GatewayClientError, match='invalid_params'):
        await rpc('prompt.cancel', session_id=owner.sid)
    with pytest.raises(GatewayClientError, match='invalid_params'):
        await rpc('prompt.cancel', session_id=owner.sid, admission_id='a', input_id='b')
    with pytest.raises(GatewayClientError, match='invalid_params'):
        await rpc('prompt.cancel', session_id=owner.sid, input_id='')
    r1 = await rpc('prompt.cancel', session_id=owner.sid, input_id='ghost-1')
    r2 = await rpc('prompt.cancel', session_id=owner.sid, input_id='ghost-1')
    assert r1['status'] == 'terminal' and r1['outcome'] == 'cancelled'
    assert r2['status'] == 'terminal' and r2['outcome'] == 'cancelled'
    s1 = await rpc('prompt.submit', session_id=owner.sid, input_id='ghost-1', text='should not run')
    s2 = await rpc('prompt.submit', session_id=owner.sid, input_id='ghost-1', text='should not run')
    assert s1['status'] == 'terminal' and s1['outcome'] == 'cancelled'
    assert s2['status'] == 'terminal' and s2['outcome'] == 'cancelled'
    assert owner.executed == []


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['cancel', 'close_session'])
async def test_stop_and_close_withdraw_acked_queued_prompt_before_interrupting_unacked_running_turn(
    owner, tmp_path, monkeypatch, action,
):
    """A is running with its submit ack delayed while B is already queued and acked: batch
    ``prompt.cancel(input_ids=[A], admission_ids=[B])`` resolves both on the authority and
    withdraws queued B BEFORE interrupting running A so B never executes."""
    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    hold, started, release_a, queued = [asyncio.Event() for _ in range(4)]
    handle, rpc, interrupt = (
        owner.authority.runner._handle_message,
        owner.wire.rpc,
        owner.authority.interrupt,
    )

    async def slow(event):
        if event.text == 'A':
            started.set()
            await hold.wait()
        return await handle(event)

    async def fast(*args, **kw):
        hold.set()
        return await interrupt(*args, **kw)

    async def wire(method, **kw):
        result = await rpc(method, **kw)
        if method == 'prompt.submit':
            if kw.get('text') == 'A':
                await release_a.wait()
            else:
                queued.set()
        return result

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = fast
    owner.wire.rpc = wire
    first = asyncio.create_task(agent.prompt([acp.text_block('A')], owner.sid))
    await asyncio.wait_for(started.wait(), 5)
    second = asyncio.create_task(agent.prompt([acp.text_block('B')], owner.sid))
    await asyncio.wait_for(queued.wait(), 5)
    await async_wait_until(lambda: len(agent._inflight) == 1, timeout=5, what='B acked')
    try:
        stop = asyncio.create_task(getattr(agent, action)(owner.sid))
        await _settled(owner, 2)
        release_a.set()
        await asyncio.wait_for(stop, 5)
        assert owner.executed == ['A']
    finally:
        hold.set()
        release_a.set()
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 5)
        agent._event_task.cancel()


@pytest.mark.asyncio
async def test_stop_cancels_concurrent_media_staging_while_another_submit_is_in_flight(
    owner, tmp_path, monkeypatch,
):
    """When A has a submit RPC in flight and B is concurrently staging media, Stop cancels both
    so B never submits or executes."""
    from acp_adapter import gateway_media

    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    sending_a, release_a, staging_b, release_stage = [asyncio.Event() for _ in range(4)]
    rpc = owner.wire.rpc
    orig_stage = gateway_media.stage_user_content

    async def delayed_stage(*args):
        staging_b.set()
        await release_stage.wait()
        return await orig_stage(*args)

    async def wire(method, **kw):
        if method == 'prompt.submit' and kw.get('text') == 'A':
            sending_a.set()
            await release_a.wait()
        return await rpc(method, **kw)

    owner.wire.rpc = wire
    first = asyncio.create_task(agent.prompt([acp.text_block('A')], owner.sid))
    await asyncio.wait_for(sending_a.wait(), 5)
    try:
        monkeypatch.setattr(gateway_media, 'stage_user_content', delayed_stage)
        second = asyncio.create_task(agent.prompt([acp.text_block('B')], owner.sid))
        await asyncio.wait_for(staging_b.wait(), 5)
        await asyncio.wait_for(agent.cancel(owner.sid), 5)
        release_a.set()
        release_stage.set()
        res_a, res_b = await asyncio.wait_for(asyncio.gather(first, second), 5)
        assert res_a.stop_reason == 'cancelled'
        assert res_b.stop_reason == 'cancelled'
        assert owner.executed == []
    finally:
        release_a.set()
        release_stage.set()
        agent._event_task.cancel()


@pytest.mark.asyncio
async def test_late_transport_failure_after_confirmed_tombstone_does_not_resurrect_retry_identity(
    owner, tmp_path, monkeypatch,
):
    """When Stop confirms a tombstone before the in-flight submit reports transport failure, the
    exception handler must not restore the cancelled retry identity: sending identical text again
    uses a fresh ``input_id`` and executes normally."""
    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    sending, release = asyncio.Event(), asyncio.Event()
    rpc = owner.wire.rpc
    seen_ids = []

    async def wire(method, **kw):
        if method == 'prompt.submit':
            seen_ids.append(kw['input_id'])
            if len(seen_ids) == 1:
                sending.set()
                await release.wait()
                raise GatewayClientError('lost ack')
        return await rpc(method, **kw)

    owner.wire.rpc = wire
    first = asyncio.create_task(agent.prompt([acp.text_block('A')], owner.sid))
    await asyncio.wait_for(sending.wait(), 5)
    try:
        await asyncio.wait_for(agent.cancel(owner.sid), 5)
        release.set()
        with pytest.raises(GatewayClientError, match='lost ack'):
            await asyncio.wait_for(first, 5)
        assert owner.sid not in agent._unacked
        assert owner.sid not in agent._unacked_inputs

        res = await asyncio.wait_for(agent.prompt([acp.text_block('A')], owner.sid), 5)
        assert seen_ids[0] != seen_ids[1]
        assert res.stop_reason == 'end_turn'
        assert owner.executed == ['A']
    finally:
        release.set()
        agent._event_task.cancel()


@pytest.mark.asyncio
async def test_stop_falls_back_cleanly_against_older_owner_rejecting_input_ids(
    owner, tmp_path, monkeypatch,
):
    """Against an older owner that rejects ``input_ids`` with ``invalid_params``, Stop falls back
    to cancelling owned admissions via ``admission_id`` and per-input deferred cancellation."""
    from hermes_cli.gateway_client import GatewayRPCError

    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    hold, started = asyncio.Event(), asyncio.Event()
    handle, rpc, interrupt = (
        owner.authority.runner._handle_message,
        owner.wire.rpc,
        owner.authority.interrupt,
    )
    fallback_calls = []

    async def slow(event):
        if event.text == 'A':
            started.set()
            await hold.wait()
        return await handle(event)

    async def fast(*args, **kw):
        hold.set()
        return await interrupt(*args, **kw)

    async def wire(method, **kw):
        if method == 'prompt.cancel' and 'input_ids' in kw:
            raise GatewayRPCError('invalid_params')
        if method == 'prompt.cancel' and 'admission_id' in kw:
            fallback_calls.append(kw['admission_id'])
        return await rpc(method, **kw)

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = fast
    owner.wire.rpc = wire
    first = asyncio.create_task(agent.prompt([acp.text_block('A')], owner.sid))
    await asyncio.wait_for(started.wait(), 5)
    # Seed a stale unacked input so Stop sends input_ids + admission_ids to the older owner.
    agent._record_unacked_input(owner.sid, 'stale-older-owner-iid')
    try:
        await asyncio.wait_for(agent.cancel(owner.sid), 5)
        await _settled(owner, 1)
        assert fallback_calls
        assert owner.sid not in agent._unacked_inputs
    finally:
        hold.set()
        await asyncio.wait_for(asyncio.gather(first, return_exceptions=True), 5)
        agent._event_task.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['cancel', 'close_session'])
async def test_stop_and_close_of_acked_transferred_steer_leave_receiving_turn_running(
    owner, tmp_path, monkeypatch, action,
):
    """Real-authority E2E: another surface's turn A is running and ACP's acknowledged queued
    prompt B (with no unacked inputs) is transferred into A via ``prompt.steer_queued``. ACP
    Stop/Close uses the batch path so the persisted-row ownership guard leaves A running."""
    from tests.gateway.test_prompt_queued_transfer import BufferedAgent

    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    hold, started, cancel_done = asyncio.Event(), asyncio.Event(), asyncio.Event()
    handle, rpc, interrupt = (
        owner.authority.runner._handle_message,
        owner.wire.rpc,
        owner.authority.interrupt,
    )
    interrupted_generations: list[int] = []
    a_generation: list[int] = []

    async def slow(event):
        if event.text == 'A':
            row = owner.authority.persistence.admissions.list(session_id=owner.sid)[0]
            a_generation.append(row.generation)
            owner.authority.adopt_agent(owner.sid, row.generation, BufferedAgent())
            started.set()
            await hold.wait()
        return await handle(event)

    async def tracked_interrupt(actor, ref, generation):
        interrupted_generations.append(generation)
        return await interrupt(actor, ref, generation)

    async def wire(method, **kw):
        result = await rpc(method, **kw)
        if method == 'prompt.cancel':
            cancel_done.set()
        return result

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = tracked_interrupt
    owner.wire.rpc = wire
    await rpc('prompt.submit', session_id=owner.sid, input_id='other-a', text='A')
    await asyncio.wait_for(started.wait(), 5)
    prompt_b = asyncio.create_task(agent.prompt([acp.text_block('B')], owner.sid))
    try:
        await async_wait_until(lambda: len(agent._inflight) == 1, timeout=5, what='B acked')
        b_aid = next(aid for sid, aid in agent._inflight if sid == owner.sid)
        assert owner.sid not in agent._unacked_inputs
        assert owner.sid not in agent._inflight_inputs
        await rpc('prompt.steer_queued', session_id=owner.sid, admission_id=b_aid)
        if action == 'cancel':
            await asyncio.wait_for(agent.cancel(owner.sid), 5)
            await asyncio.wait_for(cancel_done.wait(), 5)
            assert a_generation[0] not in interrupted_generations
            hold.set()
            await _settled(owner, 2)
        else:
            close = asyncio.create_task(agent.close_session(owner.sid))
            await asyncio.wait_for(cancel_done.wait(), 5)
            assert a_generation[0] not in interrupted_generations
            hold.set()
            await _settled(owner, 2)
            await asyncio.wait_for(close, 5)
        assert interrupted_generations == []
    finally:
        hold.set()
        await asyncio.wait_for(asyncio.gather(prompt_b, return_exceptions=True), 5)
        agent._event_task.cancel()


@pytest.mark.asyncio
async def test_older_owner_fallback_cancels_prompt_acked_before_invalid_params(
    owner, tmp_path, monkeypatch,
):
    """Against an older owner where ``prompt.submit`` gets acked BEFORE ``prompt.cancel(input_ids=...)``
    returns ``invalid_params``, the fallback cancels that exact acked admission via ``admission_id``
    instead of using the stale pre-ack snapshot."""
    from hermes_cli.gateway_client import GatewayRPCError

    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    hold, started, sending, cancel_seen, ack_delivered = [asyncio.Event() for _ in range(5)]
    handle, rpc, interrupt = (
        owner.authority.runner._handle_message,
        owner.wire.rpc,
        owner.authority.interrupt,
    )
    fallback_cancelled: list[str] = []

    async def slow(event):
        if event.text == 'A':
            started.set()
            await hold.wait()
        return await handle(event)

    async def fast(*args, **kw):
        hold.set()
        return await interrupt(*args, **kw)

    async def wire(method, **kw):
        if method == 'prompt.submit' and kw.get('text') == 'A':
            sending.set()
            await cancel_seen.wait()
            result = await rpc(method, **kw)
            ack_delivered.set()
            return result
        if method == 'prompt.cancel' and 'input_ids' in kw:
            cancel_seen.set()
            await ack_delivered.wait()
            await async_wait_until(lambda: bool(agent._inflight), timeout=5, what='A acked in ACP')
            raise GatewayRPCError('invalid_params')
        if method == 'prompt.cancel' and 'admission_id' in kw:
            fallback_cancelled.append(kw['admission_id'])
        return await rpc(method, **kw)

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = fast
    owner.wire.rpc = wire
    first = asyncio.create_task(agent.prompt([acp.text_block('A')], owner.sid))
    await asyncio.wait_for(sending.wait(), 5)
    try:
        await asyncio.wait_for(agent.cancel(owner.sid), 5)
        await _settled(owner, 1)
        assert fallback_cancelled
        assert not agent._pending_cancel_inputs
    finally:
        cancel_seen.set()
        ack_delivered.set()
        hold.set()
        await asyncio.wait_for(asyncio.gather(first, return_exceptions=True), 5)
        agent._event_task.cancel()


@pytest.mark.asyncio
async def test_older_owner_fallback_scopes_deferred_cancel_to_stopped_input_id(
    owner, tmp_path, monkeypatch,
):
    """Against an older owner where prompt A is still in flight when Stop gets ``invalid_params``,
    deferred cancellation is scoped to A's ``input_id`` so a newer prompt B submitted after Stop
    executes normally while A is cancelled upon ack."""
    from hermes_cli.gateway_client import GatewayRPCError

    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    rpc = owner.wire.rpc
    handle = owner.authority.runner._handle_message
    interrupt = owner.authority.interrupt
    sending, release, hold = [asyncio.Event() for _ in range(3)]

    async def slow(event):
        if event.text == 'A':
            await hold.wait()
            # A's deferred cancel can land after the drain already claimed A: the owner then latches the
            # Stop for that claim (no agent yet), and the agent this turn adopts obeys it (adopt_agent).
            authority = owner.authority
            if authority.pending_stops.get(owner.sid) == authority.executing[owner.sid]:
                from gateway.session_results import execution_result
                execution_result.get()['result'] = {'final_response': '', 'messages': [], 'interrupted': True}
                return None
        return await handle(event)

    async def fast(*args, **kw):
        hold.set()
        return await interrupt(*args, **kw)

    async def wire(method, **kw):
        if method == 'prompt.submit' and kw.get('text') == 'A':
            sending.set()
            await release.wait()
        if method == 'prompt.cancel' and 'input_ids' in kw:
            raise GatewayRPCError('invalid_params')
        return await rpc(method, **kw)

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = fast
    owner.wire.rpc = wire

    async def send(text):
        return (await asyncio.wait_for(agent.prompt([acp.text_block(text)], owner.sid), 5)).stop_reason

    first = asyncio.create_task(send('A'))
    try:
        await asyncio.wait_for(sending.wait(), 5)
        await asyncio.wait_for(agent.cancel(owner.sid), 5)
        second = await send('B')
        release.set()
        result = await first
        assert (result, second) == ('cancelled', 'end_turn')
        assert 'B' in owner.executed
    finally:
        hold.set()
        release.set()
        await asyncio.gather(first, return_exceptions=True)
        agent._event_task.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['cancel', 'close_session'])
async def test_older_owner_fallback_cancels_queued_before_started_when_running_ack_arrives_late(
    owner, tmp_path, monkeypatch, action,
):
    """Against an older owner where A is running with a delayed ack and B is already queued and
    acked, when A's ack lands right before ``prompt.cancel(input_ids=...)`` returns ``invalid_params``,
    the fallback classifies resolved admissions by ``prompt.receipt`` and withdraws queued B BEFORE
    interrupting running A so B never executes."""
    from hermes_cli.gateway_client import GatewayRPCError

    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    rpc = owner.wire.rpc
    handle = owner.authority.runner._handle_message
    interrupt = owner.authority.interrupt
    started, release_ack, hold = [asyncio.Event() for _ in range(3)]
    ids: dict[str, str] = {}
    order: list[str] = []

    async def slow(event):
        if event.text == 'A':
            started.set()
            await hold.wait()
        return await handle(event)

    async def fast(*args, **kw):
        hold.set()
        return await interrupt(*args, **kw)

    async def wire(method, **kw):
        if method == 'prompt.cancel':
            if 'input_ids' in kw:
                release_ack.set()
                await async_wait_until(
                    lambda: any(ids.get(aid) == 'A' for aid in agent._input_admissions.values()),
                    timeout=5, what='A ack',
                )
                raise GatewayRPCError('invalid_params')
            if 'admission_id' in kw:
                order.append(ids[kw['admission_id']])
        result = await rpc(method, **kw)
        if method == 'prompt.submit':
            ids[result['admission_id']] = kw['text']
            if kw['text'] == 'A':
                await release_ack.wait()
        return result

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = fast
    owner.wire.rpc = wire
    a = asyncio.create_task(agent.prompt([acp.text_block('A')], owner.sid))
    await asyncio.wait_for(started.wait(), 5)
    b = asyncio.create_task(agent.prompt([acp.text_block('B')], owner.sid))
    await async_wait_until(lambda: len(agent._inflight) == 1, timeout=5, what='B ack')
    try:
        await asyncio.wait_for(getattr(agent, action)(owner.sid), 5)
        await _settled(owner, 2)
        assert order[:2] == ['B', 'A']
        assert owner.executed == ['A']
    finally:
        hold.set()
        release_ack.set()
        await asyncio.wait_for(asyncio.gather(a, b, return_exceptions=True), 5)
        agent._event_task.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize('queued_texts', ['B', 'BC'])
async def test_older_owner_fallback_defers_late_running_ack_until_queued_withdrawn(
    owner, tmp_path, monkeypatch, queued_texts,
):
    """Against an older owner where A is running with a delayed ack and 1 or 2 siblings (B / B+C)
    are queued and acked, if A's ack lands AFTER ``invalid_params`` while the fallback is
    classifying or withdrawing queued siblings, A's deferred cancel waits until every queued
    sibling is withdrawn so none executes."""
    from hermes_cli.gateway_client import GatewayRPCError

    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    rpc = owner.wire.rpc
    handle = owner.authority.runner._handle_message
    interrupt = owner.authority.interrupt
    started, release_ack, hold, ran_queued = [asyncio.Event() for _ in range(4)]
    ids: dict[str, str] = {}
    order: list[str] = []

    async def slow(event):
        if event.text == 'A':
            started.set()
            await hold.wait()
        else:
            ran_queued.set()
        return await handle(event)

    async def fast(*args, **kw):
        hold.set()
        return await interrupt(*args, **kw)

    async def wire(method, **kw):
        if method == 'prompt.cancel':
            if 'input_ids' in kw:
                raise GatewayRPCError('invalid_params')
            text = ids[kw['admission_id']]
            if text == 'B' and not release_ack.is_set():
                release_ack.set()
                await async_wait_until(
                    lambda: any(ids.get(aid) == 'A' for aid in agent._input_admissions.values()),
                    timeout=5, what='A late ack while B cancel in transit',
                )
            order.append(text)
        result = await rpc(method, **kw)
        if method == 'prompt.receipt' and len(queued_texts) > 1 and not release_ack.is_set():
            release_ack.set()
            await async_wait_until(
                lambda: any(ids.get(aid) == 'A' for aid in agent._input_admissions.values()),
                timeout=5, what='A late ack during classification',
            )
        if method == 'prompt.submit':
            ids[result['admission_id']] = kw['text']
            if kw['text'] == 'A':
                await release_ack.wait()
        return result

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = fast
    owner.wire.rpc = wire
    tasks = []
    prompts = 'A' + queued_texts
    try:
        for n, text in enumerate(prompts):
            tasks.append(asyncio.create_task(agent.prompt([acp.text_block(text)], owner.sid)))
            await asyncio.wait_for(started.wait(), 5)
            await async_wait_until(lambda: len(agent._inflight) == n, timeout=5, what='ack')
        await asyncio.wait_for(agent.cancel(owner.sid), 5)
        await _settled(owner, len(prompts))
        assert not ran_queued.is_set(), (order, owner.executed)
        assert set(order[:len(queued_texts)]) == set(queued_texts)
        assert order[len(queued_texts)] == 'A'
        assert owner.executed == ['A']
    finally:
        hold.set()
        release_ack.set()
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 5)
        agent._event_task.cancel()


@pytest.mark.asyncio
async def test_older_owner_fallback_withdraws_late_acked_queued_before_interrupting_running(
    owner, tmp_path, monkeypatch,
):
    """Inverse older-owner race: A is running and acknowledged while B is queued with its ack
    delayed. When B's ack lands during A's ``prompt.receipt`` classification, the fallback
    re-scans newly resolved ``input_ids`` and withdraws queued B BEFORE interrupting A so B never
    executes."""
    from hermes_cli.gateway_client import GatewayRPCError

    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    hold, started, queued, ack = [asyncio.Event() for _ in range(4)]
    handle, rpc, interrupt = (
        owner.authority.runner._handle_message,
        owner.wire.rpc,
        owner.authority.interrupt,
    )
    ids: dict[str, str] = {}
    order: list[str] = []

    async def slow(event):
        if event.text == 'A':
            started.set()
            await hold.wait()
        return await handle(event)

    async def fast(*args, **kw):
        hold.set()
        return await interrupt(*args, **kw)

    async def wire(method, **kw):
        if method == 'prompt.cancel':
            if 'input_ids' in kw:
                raise GatewayRPCError('invalid_params')
            order.append(ids[kw['admission_id']])
        result = await rpc(method, **kw)
        if method == 'prompt.receipt' and not ack.is_set():
            ack.set()
            await async_wait_until(
                lambda: any(ids.get(aid) == 'B' for aid in agent._input_admissions.values()),
                timeout=5, what='B acked during A classify',
            )
        if method == 'prompt.submit':
            ids[result['admission_id']] = kw['text']
            if kw['text'] == 'B':
                assert result['status'] == 'queued'
                queued.set()
                await ack.wait()
        return result

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = fast
    owner.wire.rpc = wire
    first = asyncio.create_task(agent.prompt([acp.text_block('A')], owner.sid))
    await asyncio.wait_for(started.wait(), 5)
    await async_wait_until(lambda: len(agent._inflight) == 1, timeout=5, what='A ack')
    second = asyncio.create_task(agent.prompt([acp.text_block('B')], owner.sid))
    await asyncio.wait_for(queued.wait(), 5)
    try:
        await asyncio.wait_for(agent.cancel(owner.sid), 5)
        await _settled(owner, 2)
        assert order[0] == 'B'
        assert 'A' in order
        assert owner.executed == ['A']
    finally:
        hold.set()
        ack.set()
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 5)
        agent._event_task.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['cancel', 'close_session'])
async def test_older_owner_fallback_of_transferred_steer_never_interrupts_receiving_turn(
    owner, tmp_path, monkeypatch, action,
):
    """Against an older owner that rejects batch ``prompt.cancel`` with ``invalid_params``,
    when another surface owns running turn A, ACP's queued B is steered into A, and ACP queues C,
    Stop/Close withdraws C and fails closed on B's ``stale_generation`` refusal without ever
    escalating to ``session.interrupt`` on A."""
    from hermes_cli.gateway_client import GatewayRPCError
    from tests.gateway.test_prompt_queued_transfer import BufferedAgent

    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    real = owner.wire.rpc
    started, release, fallback_done = [asyncio.Event() for _ in range(3)]
    run = owner.authority.runner._handle_message
    receiver: list[int] = []
    interrupts: list[int] = []
    tasks = []

    async def slow(event):
        if event.text == 'A':
            row = owner.authority.persistence.admissions.list(session_id=owner.sid)[0]
            receiver.append(row.generation)
            owner.authority.adopt_agent(owner.sid, row.generation, BufferedAgent())
            started.set()
            await release.wait()
        return await run(event)

    async def legacy(method, **params):
        if method == 'prompt.cancel' and 'admission_ids' in params:
            raise GatewayRPCError('invalid_params')
        if method == 'session.interrupt':
            interrupts.append(params['execution_generation'])
        try:
            return await real(method, **params)
        finally:
            if method == 'prompt.cancel' and params.get('admission_id') == b_aid:
                fallback_done.set()

    owner.authority.runner._handle_message = slow
    owner.wire.rpc = legacy
    await real('prompt.submit', session_id=owner.sid, input_id='other-a', text='A')
    await asyncio.wait_for(started.wait(), 5)
    b_aid = None
    try:
        for n, text in enumerate(['B', 'C'], 1):
            tasks.append(asyncio.create_task(agent.prompt([acp.text_block(text)], owner.sid)))
            await async_wait_until(lambda: len(agent._inflight) == n, timeout=5, what=text)
            if text == 'B':
                b_aid = agent._admissions[owner.sid]
                await real('prompt.steer_queued', session_id=owner.sid, admission_id=b_aid)
        if action == 'cancel':
            await asyncio.wait_for(agent.cancel(owner.sid), 5)
            await asyncio.wait_for(fallback_done.wait(), 5)
            assert receiver[0] not in interrupts
            release.set()
            await _settled(owner, 3)
        else:
            close = asyncio.create_task(agent.close_session(owner.sid))
            await asyncio.wait_for(fallback_done.wait(), 5)
            assert receiver[0] not in interrupts
            release.set()
            await _settled(owner, 3)
            await asyncio.wait_for(close, 5)
        assert interrupts == []
        assert 'C' not in owner.executed
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 5)
        agent._event_task.cancel()


@pytest.mark.asyncio
async def test_stop_preserves_acked_queued_prompt_text_for_follow_up(owner, tmp_path, monkeypatch):
    """Real-SessionAuthority E2E for #158471: A is running and B is queued and acked. Stop retains
    only B (never A) and attaches it once to follow-up C; a later follow-up D is plain D."""
    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    hold, started = asyncio.Event(), asyncio.Event()
    handle, interrupt = owner.authority.runner._handle_message, owner.authority.interrupt

    async def slow(event):
        if event.text == 'A':
            started.set()
            await hold.wait()
        return await handle(event)

    async def fast(*args, **kw):
        hold.set()
        return await interrupt(*args, **kw)

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = fast
    first = asyncio.create_task(agent.prompt([acp.text_block('A')], owner.sid))
    await asyncio.wait_for(started.wait(), 5)
    second = asyncio.create_task(agent.prompt([acp.text_block('B')], owner.sid))
    await async_wait_until(lambda: len(agent._inflight) == 2, timeout=5, what='both acked')
    try:
        await asyncio.wait_for(agent.cancel(owner.sid), 5)
        await _settled(owner, 2)
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 5)
        assert owner.executed == ['A']

        c = await asyncio.wait_for(agent.prompt([acp.text_block('C')], owner.sid), 5)
        d = await asyncio.wait_for(agent.prompt([acp.text_block('D')], owner.sid), 5)
        assert c.stop_reason == 'end_turn'
        assert d.stop_reason == 'end_turn'
        assert owner.executed == ['A', 'B\n\nUser correction/guidance after interrupt: C', 'D']
    finally:
        hold.set()
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 5)
        agent._event_task.cancel()


@pytest.mark.asyncio
async def test_stop_preserves_tombstoned_inflight_submit_text_for_follow_up(owner, tmp_path, monkeypatch):
    """Real-SessionAuthority E2E for #158471: B's submit is delayed until Stop tombstones it by
    input_id before interrupting A. Follow-up C receives B's text once (never A's)."""
    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    hold, started, sending, tombstoned = [asyncio.Event() for _ in range(4)]
    handle, rpc, interrupt = (
        owner.authority.runner._handle_message,
        owner.wire.rpc,
        owner.authority.interrupt,
    )

    async def slow(event):
        if event.text == 'A':
            started.set()
            await hold.wait()
        return await handle(event)

    async def fast(*args, **kw):
        hold.set()
        return await interrupt(*args, **kw)

    async def wire(method, **kw):
        if method == 'prompt.submit' and kw.get('text') == 'B':
            sending.set()
            await tombstoned.wait()
        result = await rpc(method, **kw)
        if method == 'prompt.cancel' and ('input_id' in kw or 'input_ids' in kw):
            tombstoned.set()
        return result

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = fast
    owner.wire.rpc = wire
    first = asyncio.create_task(agent.prompt([acp.text_block('A')], owner.sid))
    await asyncio.wait_for(started.wait(), 5)
    second = asyncio.create_task(agent.prompt([acp.text_block('B')], owner.sid))
    await asyncio.wait_for(sending.wait(), 5)
    try:
        await asyncio.wait_for(agent.cancel(owner.sid), 5)
        assert (await asyncio.wait_for(second, 5)).stop_reason == 'cancelled'
        await _settled(owner, 1)
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 5)

        c = await asyncio.wait_for(agent.prompt([acp.text_block('C')], owner.sid), 5)
        assert c.stop_reason == 'end_turn'
        assert owner.executed == ['A', 'B\n\nUser correction/guidance after interrupt: C']
    finally:
        hold.set()
        tombstoned.set()
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 5)
        agent._event_task.cancel()


@pytest.mark.asyncio
async def test_close_queued_prompt_does_not_carry_text_into_reopened_session(owner, tmp_path, monkeypatch):
    """Real-SessionAuthority E2E: closing a session cancels queued B without carrying B into a
    reopened session's follow-up prompt C."""
    monkeypatch.chdir(tmp_path)
    agent = await _acp(owner)
    hold, started = asyncio.Event(), asyncio.Event()
    handle, interrupt = owner.authority.runner._handle_message, owner.authority.interrupt

    async def slow(event):
        if event.text == 'A':
            started.set()
            await hold.wait()
        return await handle(event)

    async def fast(*args, **kw):
        hold.set()
        return await interrupt(*args, **kw)

    owner.authority.runner._handle_message = slow
    owner.authority.interrupt = fast
    first = asyncio.create_task(agent.prompt([acp.text_block('A')], owner.sid))
    await asyncio.wait_for(started.wait(), 5)
    second = asyncio.create_task(agent.prompt([acp.text_block('B')], owner.sid))
    await async_wait_until(lambda: len(agent._inflight) == 2, timeout=5, what='both acked')
    try:
        await asyncio.wait_for(agent.close_session(owner.sid), 5)
        await _settled(owner, 2)
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 5)
        assert owner.executed == ['A']

        await agent.load_session(cwd=str(tmp_path), session_id=owner.sid)
        c = await asyncio.wait_for(agent.prompt([acp.text_block('C')], owner.sid), 5)
        assert c.stop_reason == 'end_turn'
        assert owner.executed == ['A', 'C']
    finally:
        hold.set()
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 5)
        agent._event_task.cancel()
