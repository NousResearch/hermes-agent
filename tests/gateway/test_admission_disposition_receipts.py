"""Public admission receipts (ACK/DROP/RETRY) through the adapter's ``handle_message`` entry.

The three paths a polling transport's contract had left unsettled: an idle input the full FIFO
refuses (must stay RETRY, never ACK before the authority's verdict), a busy inline command that
ran and replied (must ACK before the reply, so the same GUID is not replayed), and ``/stop``
discarding a held burst (every waiter must DROP with the same reason, never RETRY).

Real GatewayRunner, adapter, SessionAuthority and drain over SQLite; the running turn is a
stand-in, as in the other admission tests.
"""
import asyncio
import dataclasses

import pytest

from gateway import chat_mute
from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_authority import admission_row, initialize_session_authority
from gateway.session_results import execution_result
from persistence_assembly import close_stores_under
from tests.gateway.test_shared_busy_receive_loop import Adapter
from tests.waiting import async_wait_until

SOURCE_USER = 'fixture-user'


def _rows(authority):
    return [admission_row(row) for sid in list(authority.sessions)
            for row in authority.persistence.admissions.list(session_id=sid, pending_only=False)]


def _photo(source, tmp_path, n):
    path = tmp_path / f'p{n}.png'
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + bytes(24) + bytes([n]))
    return MessageEvent(text='', message_type=MessageType.PHOTO, source=source, message_id=f'P{n}',
                        media_urls=[str(path)], media_types=['image/png'])


@pytest.mark.asyncio
async def test_idle_adapter_waits_for_admission_and_retries_an_overflow(tmp_path, monkeypatch):
    """P1: an opted-in poller must not retire idle input a full FIFO refuses.

    The idle branch acknowledged as soon as the processing task existed, so the ``queue_full``
    refusal and its notice arrived after the transport had already retired the input. The receipt
    must be RETRY (no overflow row) and the same GUID is admitted exactly once after the drain.
    """
    from gateway import session_finite
    from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX

    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', SOURCE_USER)
    executed = []

    async def execute(auth, ref, row):
        executed.append(row['request_id'])
        return 'ok'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)

    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.wait_for_gateway_admission = True
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='idle-full')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='full-chat', chat_type='dm', user_id=SOURCE_USER)
    try:
        with monkeypatch.context() as m:
            m.setattr(authority, '_schedule', lambda ref: None)  # drain stopped: rows stay queued
            for i in range(ADMISSION_QUEUE_MAX):
                seed = MessageEvent(text=f'seed {i}', source=source, message_id=f'seed-{i}')
                await authority.admit_native(seed)
        assert len(_rows(authority)) == ADMISSION_QUEUE_MAX

        overflow = MessageEvent(text='overflow', source=source, message_id='o1')
        await adapter.handle_message(overflow)
        assert (overflow.gateway_status, overflow.gateway_drop_reason) == ('RETRY', None)
        assert any('Too many messages' in text for text in adapter.sent), adapter.sent

        await async_wait_until(lambda: len(executed) == ADMISSION_QUEUE_MAX, timeout=15,
                               what='the full FIFO to drain')
        assert 'o1' not in executed, 'the overflow ran although it was refused'

        # The transport follows RETRY: the same GUID offered after the drain runs exactly once.
        retry = MessageEvent(text='overflow', source=source, message_id='o1')
        await adapter.handle_message(retry)
        assert (retry.gateway_status, retry.gateway_drop_reason) == ('ACK', None)
        await async_wait_until(lambda: executed.count('o1') == 1, timeout=15, what='the retried input runs')
    finally:
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_busy_inline_command_through_handle_message_acks_once(tmp_path, monkeypatch):
    """P1: a bypass command answered inline while the session is busy carries ACK, not RETRY.

    RETRY after a completed command would make a polling transport replay the same GUID and run
    it twice (a bare ``/mute`` toggles back off). An explicit DROP and a missing handler keep
    their own disposition instead of being promoted to ACK.
    """
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', SOURCE_USER)
    monkeypatch.setattr(chat_mute, 'get_process_hermes_home', lambda: tmp_path)

    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='busy-inline')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='mute-chat', chat_type='dm', user_id=SOURCE_USER)
    running, finish = asyncio.Event(), asyncio.Event()

    async def turn(event, source, quick_key, run_generation):
        if event.text == 'A':
            running.set()
            await finish.wait()
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    try:
        await adapter.handle_message(MessageEvent(text='A', source=source, message_id='A'))
        await asyncio.wait_for(running.wait(), 10)

        mute = MessageEvent(text='/mute 1m', source=source, message_id='mute-1')
        await adapter.handle_message(mute)
        assert (mute.gateway_status, mute.gateway_drop_reason) == ('ACK', None)
        assert chat_mute.is_muted(runner._voice_key_for_source(source))
        confirmations = [text for text in adapter.sent if text]
        assert len(confirmations) == 1, adapter.sent

        # A handler that recorded a terminal DROP (e.g. refused the sender) keeps it: the inline
        # path must not promote a refusal to ACK just because the handler returned.
        real_handler = adapter._message_handler

        async def refusing_handler(event):
            event._gateway_drop('unauthorized')
            return 'denied'

        adapter.set_message_handler(refusing_handler)
        refused = MessageEvent(text='/mute 1m', source=source, message_id='mute-2')
        await adapter.handle_message(refused)
        assert (refused.gateway_status, refused.gateway_drop_reason) == ('DROP', 'unauthorized')
        adapter.set_message_handler(real_handler)

        # A missing handler is genuine unavailability: the event stays retryable.
        adapter.set_message_handler(None)
        orphan = MessageEvent(text='/mute 1m', source=source, message_id='mute-3')
        await adapter.handle_message(orphan)
        assert (orphan.gateway_status, orphan.gateway_drop_reason) == ('RETRY', None)
    finally:
        finish.set()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_stop_discarding_a_held_burst_drops_every_waiter(tmp_path, monkeypatch):
    """P2: ``/stop`` dropping a held burst is terminal for the head and every absorbed caller.

    ``discard_busy_burst`` used to resolve the burst without a reason, so the receipt copy this
    PR adds handed RETRY to both waiters and a poller re-offered the discarded caption.
    """
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', SOURCE_USER)
    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='burst-stop')
    runner._wire_adapter_handlers(adapter)
    adapter._busy_text_debounce_seconds = 30.0
    adapter._busy_text_hard_cap_seconds = 60.0
    source = adapter.build_source(chat_id='burst-chat', chat_type='dm', user_id=SOURCE_USER)
    key = adapter._event_session_key(MessageEvent(text='', source=source))
    running, finish, executed = asyncio.Event(), asyncio.Event(), []

    async def turn(event, source, quick_key, run_generation):
        executed.append(event.text)
        if event.text == 'A':
            running.set()
            await finish.wait()
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    first = second = None
    try:
        await adapter.handle_message(MessageEvent(text='A', source=source, message_id='A'))
        await asyncio.wait_for(running.wait(), 10)

        head = _photo(source, tmp_path, 1)
        follower = _photo(source, tmp_path, 2)
        first = asyncio.create_task(adapter.handle_message(head))
        await async_wait_until(lambda: key in getattr(adapter, '_shared_bursts', {}), timeout=5,
                               what='the burst held')
        second = asyncio.create_task(adapter.handle_message(follower))
        await async_wait_until(lambda: len(getattr(adapter, '_shared_bursts', {}).get(key, None).absorbed
                                          if key in getattr(adapter, '_shared_bursts', {}) else 0) == 1,
                               timeout=5, what='the follower absorbed')
        assert not first.done() and not second.done()

        stop = MessageEvent(text='/stop', source=source, message_id='S')
        await adapter.handle_message(stop)
        await asyncio.wait_for(asyncio.gather(first, second), 10)
        for event in (head, follower):
            assert (event.gateway_status, event.gateway_drop_reason) == ('DROP', 'stopped')
        assert [row['request_id'] for row in _rows(authority)] == ['A']  # neither photo was admitted

        finish.set()
        await async_wait_until(lambda: key not in adapter._shared_bursts and 'A' in executed, timeout=15,
                               what='the stopped turn to settle')
        fresh = MessageEvent(text='after', source=source, message_id='after-1')
        await adapter.handle_message(fresh)
        await async_wait_until(lambda: 'after' in executed, timeout=15, what='a fresh input after stop runs')
    finally:
        finish.set()
        for task in (first, second):
            if task is not None and not task.done():
                task.cancel()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


def test_disposition_reaches_the_transport_through_a_plugin_rewrite():
    """A ``pre_gateway_dispatch`` rewrite is a ``dataclasses.replace`` copy (``_rewritten_from``):
    a verdict recorded on the copy must reach the event the transport handed to ``handle_message``."""
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='c1', chat_type='dm', user_id=SOURCE_USER)

    accepted = MessageEvent(text='hi', source=source, message_id='m1')
    copy = dataclasses.replace(accepted, text='rewritten')
    copy._rewritten_from = accepted
    copy._gateway_accept()
    assert (accepted.gateway_status, accepted.gateway_drop_reason) == ('ACK', None)

    dropped = MessageEvent(text='hi', source=source, message_id='m2')
    copy = dataclasses.replace(dropped, text='rewritten')
    copy._rewritten_from = dropped
    copy._gateway_drop('unauthorized')
    assert (dropped.gateway_status, dropped.gateway_drop_reason) == ('DROP', 'unauthorized')
