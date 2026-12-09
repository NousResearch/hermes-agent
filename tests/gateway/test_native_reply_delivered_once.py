"""A native reply reaches the chat exactly once even when an already-running drain claims and
runs the admission before ``admit_message`` resumes to register its delivery waiter
(andrexibiza-6, andrexibiza-5480238075-1). Every native reply goes through one of two senders:
the drain's ``deliver_settled`` (no live waiter) or the waiting adapter lifecycle."""
import asyncio

import pytest

from gateway.session_contract import Submission
from tests.gateway.test_shared_busy_receive_loop import Adapter
from tests.waiting import async_wait_until


@pytest.mark.asyncio
async def test_native_waiter_registered_after_the_claim_still_gets_the_only_delivery(tmp_path, monkeypatch):
    from gateway import session_ingress
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession
    from gateway.session_contract import SessionActor, SessionRef
    from tests.gateway.test_prompt_attachments import _authority as _store_authority

    turn_started = asyncio.Event()

    async def answer(event):
        turn_started.set()
        return 'model reply'
    authority = await _store_authority(tmp_path, monkeypatch, answer)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='c')
    authority.sessions['s'] = LiveSession(source, 's')
    authority.runner._adapter_for_source = lambda source: object()
    drain_sent = []

    async def deliver(adapter, event, session_key, response):
        drain_sent.append(response)
    monkeypatch.setattr(session_ingress, 'deliver_response', deliver)
    actor = SessionActor('human', 'p', frozenset({'session:submit'}), 't')

    async def admit_native(event):
        receipt = await authority.submit(actor, Submission('m1', SessionRef('p', 's'), {'text': 'hi'}, 'queue'))
        # The admitting caller resumes only after the drain already claimed and started the turn.
        await turn_started.wait()
        return receipt
    monkeypatch.setattr(authority, 'admit_native', admit_native)
    adapter_sent = await asyncio.wait_for(
        session_ingress.admit_message(authority, MessageEvent(text='hi', source=source)), 10)
    await asyncio.wait_for(authority.sessions['s'].task, 10)
    deliveries = drain_sent + ([adapter_sent] if adapter_sent else [])
    assert deliveries == ['model reply'], f'the reply was sent {len(deliveries)} times: {deliveries}'
    assert not authority.native_waiters and not authority.pending_deliveries


@pytest.mark.asyncio
@pytest.mark.parametrize('action', [
    'restart', 'connecting', 'stop', 'cancel', 'already-sending', 'stalled-send', 'failed-cleanup',
])
async def test_platform_reconcile_preserves_native_reply_after_retirement(monkeypatch, caplog, action):
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.run_platform_reconcile import BuildPrint
    from gateway.session_authority import initialize_session_authority
    from gateway.session_results import execution_result

    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', 'fixture-user')
    monkeypatch.setattr('hermes_cli.gateway._get_restart_drain_timeout', lambda: 0.0)
    platform = Platform.TELEGRAM
    old, replacement = Adapter(), Adapter()
    runner = GatewayRunner(GatewayConfig(platforms={platform: old.config}))
    old.gateway_runner = replacement.gateway_runner = runner
    runner.adapters[platform] = old
    runner._running = True
    runner._primary_build_prints = {platform: BuildPrint('old', 'env')}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='owner')
    runner._wire_adapter_handlers(old)
    source = old.build_source(chat_id='retiring-chat', thread_id='42', user_id='fixture-user')
    event = MessageEvent(text='hello', source=source, message_id='m1')
    key = old._event_session_key(event)
    running, finish, sending, awaiting_adapter = (asyncio.Event() for _ in range(4))
    release_send = asyncio.Event()
    cleanup_fails = action in ('stalled-send', 'failed-cleanup')
    post_delivery, marker_at_ledger = [], []

    async def turn(event, source, quick_key, run_generation):
        assert await runner._mark_durable_active_turn(event, quick_key)
        event._hermes_run_generation = run_generation
        runner._bind_adapter_run_generation(old, key, run_generation)

        async def after_send():
            post_delivery.append(old.sent + replacement.sent)

        old.register_post_delivery_callback(key, after_send, generation=run_generation)
        runner._running_agents[key] = object()
        running.set()
        try:
            await finish.wait()
        finally:
            runner._running_agents.pop(key, None)
        execution_result.get()['result'] = {'final_response': 'model reply', 'messages': []}
        return 'model reply'

    async def send_started(chat_id, content, **kwargs):
        await Adapter.send(old, chat_id, content, **kwargs)
        sending.set()
        await asyncio.Future()  # the transport accepted the send, but its ack has yet to reach Hermes

    async def hot_start(items):
        for platform, _, _ in items:
            if action == 'connecting':
                finish.set()
                await asyncio.wait_for(awaiting_adapter.wait(), 5)
            assert await replacement.connect()
            runner.adapters[platform] = replacement

    real_record = replacement._record_delivery_obligation

    async def record(event, session_key, *args):
        marker_at_ledger.append(runner.session_store._entries[key].active_turn_token)
        return await real_record(event, session_key, *args)

    fresh = GatewayConfig(platforms={} if action == 'stop' else {platform: replacement.config})
    wanted = {p: (config, BuildPrint('new', 'env')) for p, config in fresh.platforms.items()}
    monkeypatch.setattr(runner, '_load_primary_platforms_now', lambda: (fresh, wanted, {}, False, None))
    monkeypatch.setattr(runner, '_hot_start_primary_platforms', hot_start)
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    monkeypatch.setattr(replacement, '_record_delivery_obligation', record)
    if action == 'connecting':
        admit = authority.admit_native

        async def late_admit(event):
            receipt = await admit(event)
            await running.wait()  # the drain claims the turn before its native waiter registers
            return receipt

        monkeypatch.setattr(authority, 'admit_native', late_admit)
    elif action == 'already-sending':
        monkeypatch.setattr(old, 'send', send_started)
    elif action == 'stalled-send':
        async def stalled_send(chat_id, content, **kwargs):
            sending.set()
            await release_send.wait()
            return await Adapter.send(replacement, chat_id, content, **kwargs)

        monkeypatch.setattr(replacement, 'send', stalled_send)
        monkeypatch.setattr('gateway.session_authority._MARKER_RELEASE_WAIT_S', 0.01)
    if cleanup_fails:
        def fail_cleanup(*args, **kwargs):
            raise RuntimeError('replacement post-delivery failed')

        monkeypatch.setattr(replacement, 'pop_post_delivery_callback', fail_cleanup)

    await old.handle_message(event)
    (caller,) = old._session_tasks.values()
    await asyncio.wait_for(running.wait(), 10)
    (live,) = authority.sessions.values()
    drain = live.task
    marker = runner.session_store._entries[key]
    assert marker.active_turn_token is not None and key in runner._snapshot_running_agents()
    await async_wait_until(lambda: authority.waiters, timeout=5, what='native delivery waiter')
    if action == 'connecting':
        (waiter,) = authority.waiters.values()
        resolve = runner._adapter_for_source

        def watch_resolution(source):
            adapter = resolve(source)
            if adapter is None and waiter.done():
                awaiting_adapter.set()
            return adapter

        monkeypatch.setattr(runner, '_adapter_for_source', watch_resolution)
    handoff = None
    try:
        if action == 'already-sending':
            finish.set()
            await asyncio.wait_for(sending.wait(), 10)
        if action == 'cancel':
            await asyncio.wait_for(old.cancel_session_processing(key), 10)
        else:
            async with runner._reconcile_lock():
                plan, _, _ = await asyncio.wait_for(runner._apply_primary_platform_plan('test'), 10)
            assert (plan.stop if action == 'stop' else plan.restart) == (platform,)
            assert runner.adapters.get(platform) is (None if action == 'stop' else replacement)
        assert caller.cancelled()
        if action in ('restart', 'stop', 'stalled-send', 'failed-cleanup'):
            assert not drain.done() and marker.active_turn_token is not None
        if action == 'stalled-send':
            (adopter,) = authority.marker_adopters.values()
            handoff = adopter._retired_reply_task
    finally:
        finish.set()
        if handoff is None:
            await asyncio.wait_for(drain, 10)
        else:
            try:
                await asyncio.wait_for(sending.wait(), 10)
                await asyncio.wait_for(asyncio.shield(drain), 2)
                assert not handoff.done() and not replacement.sent
            finally:
                release_send.set()
                _, pending = await asyncio.wait({drain, handoff}, timeout=10)
                assert not pending

    (row,) = authority.persistence.admissions.list(session_id=marker.session_id, pending_only=False)
    assert (row.status, row.outcome) == ('terminal', 'completed')
    assert not runner.session_store._entries[key].active_turn_token
    assert old.sent == (['model reply'] if action == 'already-sending' else [])
    restarted = action in ('restart', 'connecting', 'stalled-send', 'failed-cleanup')
    assert replacement.sent == (['model reply'] if restarted else [])
    warnings = [record for record in caplog.records if 'no live telegram adapter' in record.message]
    assert len(warnings) == (1 if action == 'stop' else 0)
    failures = [record for record in caplog.records if 'Retired reply handoff for admission' in record.message]
    assert len(failures) == int(cleanup_fails)
    if cleanup_fails:
        assert str(failures[0].exc_info[1]) == 'replacement post-delivery failed'
    if restarted:
        assert len(marker_at_ledger) == 1 and marker_at_ledger[0] is not None
        assert post_delivery == [['model reply']]
