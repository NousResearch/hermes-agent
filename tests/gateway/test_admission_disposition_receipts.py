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
import time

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
    it twice (a bare ``/mute`` toggles back off). An explicit DROP and a missing/broken handler
    keep their own disposition instead of being promoted to ACK.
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

        mute = MessageEvent(text='/mute', source=source, message_id='mute-1')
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
        refused = MessageEvent(text='/mute', source=source, message_id='mute-2')
        await adapter.handle_message(refused)
        assert (refused.gateway_status, refused.gateway_drop_reason) == ('DROP', 'unauthorized')
        adapter.set_message_handler(real_handler)

        # A handler that raises leaves the input retryable: nothing is presented as handled.
        async def broken_handler(event):
            raise RuntimeError('boom')

        adapter.set_message_handler(broken_handler)
        broken = MessageEvent(text='/mute', source=source, message_id='mute-3')
        await adapter.handle_message(broken)
        assert (broken.gateway_status, broken.gateway_drop_reason) == ('RETRY', None)
        adapter.set_message_handler(real_handler)

        # A missing handler is genuine unavailability: the event stays retryable.
        adapter.set_message_handler(None)
        orphan = MessageEvent(text='/mute', source=source, message_id='mute-4')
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
    a verdict recorded on the copy (even a second copy of it) must reach the event the transport
    handed to ``handle_message``."""
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='c1', chat_type='dm', user_id=SOURCE_USER)

    accepted = MessageEvent(text='hi', source=source, message_id='m1')
    copy_a = dataclasses.replace(accepted, text='rewritten once')
    copy_a._rewritten_from = accepted
    copy_b = dataclasses.replace(copy_a, text='rewritten twice')
    copy_b._rewritten_from = copy_a
    copy_b._gateway_accept()
    assert (accepted.gateway_status, accepted.gateway_drop_reason) == ('ACK', None)

    dropped = MessageEvent(text='hi', source=source, message_id='m2')
    copy_a = dataclasses.replace(dropped, text='rewritten once')
    copy_a._rewritten_from = dropped
    copy_b = dataclasses.replace(copy_a, text='rewritten twice')
    copy_b._rewritten_from = copy_a
    copy_b._gateway_drop('unauthorized')
    assert (dropped.gateway_status, dropped.gateway_drop_reason) == ('DROP', 'unauthorized')

def _hold_capture(monkeypatch):
    """The real media capture, held on an Event: an earlier same-route admission still capturing."""
    import threading
    import gateway.session_envelope as envelope
    import gateway.session_ingress_media as media
    entered, release = threading.Event(), threading.Event()
    real_capture = media.capture_native_media

    def held(paths):
        entered.set()
        release.wait(15.0)
        return real_capture(paths)
    monkeypatch.setattr(envelope, 'capture_native_media', held)
    return entered, release


@pytest.mark.asyncio
async def test_idle_admission_settles_on_the_verdict_not_on_its_route_position(tmp_path, monkeypatch):
    """Finding A: the acceptance future also resolves on a position release (``queued()``) while
    another admission of the same route still holds the lock — before the authority decided. The
    idle wait must not turn that into ACK: a stop fenced while the input queues still drops it."""
    from gateway import session_finite

    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', SOURCE_USER)
    executed = []

    async def execute(auth, ref, row):
        executed.append(row['request_id'])
        return 'ok'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)

    entered, release = _hold_capture(monkeypatch)
    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.wait_for_gateway_admission = True
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='idle-verdict')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='verdict-chat', chat_type='dm', user_id=SOURCE_USER)
    key = runner._session_key_for_source(source)
    clip = tmp_path / 'clip.mp4'
    clip.write_bytes(b'video-bytes' * 100)
    first = second = None
    try:
        warm = MessageEvent(text='warm', source=source, message_id='w0')
        await adapter.handle_message(warm)
        assert warm.gateway_status == 'ACK'
        await async_wait_until(lambda: 'w0' in executed and key not in adapter._active_sessions, timeout=15,
                               what='the route committed and the adapter guard released')

        video = MessageEvent(text='', message_type=MessageType.VIDEO, source=source, message_id='v1',
                             media_urls=[str(clip)], media_types=['video/mp4'])
        first = asyncio.create_task(authority.admit_native(video))
        assert await asyncio.to_thread(entered.wait, 5)
        queued_event = MessageEvent(text='queued behind the capture', source=source, message_id='t1')
        second = asyncio.create_task(adapter.handle_message(queued_event))
        await async_wait_until(lambda: authority._route_turns.get(key, (None, 0))[1] >= 2, timeout=5,
                               what='the idle input queued behind the capture')
        assert not second.done(), 'the idle wait returned on the route position, before any verdict'

        await runner._hm_stop_owner_turn(key)  # an accepted /stop fences the route
        release.set()
        await asyncio.wait_for(asyncio.gather(first, second, return_exceptions=True), 15)
        assert (queued_event.gateway_status, queued_event.gateway_drop_reason) == ('DROP', 'stale_generation')
        assert 't1' not in [row['request_id'] for row in _rows(authority)], _rows(authority)
        await async_wait_until(lambda: all(row['status'] == 'terminal' for row in _rows(authority)), timeout=15,
                               what='the admitted rows to settle')
    finally:
        release.set()
        for task in (first, second):
            if task is not None and not task.done():
                task.cancel()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_internal_wake_stays_scheduled_on_an_opted_in_adapter(tmp_path, monkeypatch):
    """An internal wake for a chat with no committed route falls back to adapter.handle_message
    (``admit_route_wake`` returns False). It has no FIFO admission: the opt-in wait must not hold
    it for the whole turn nor lose its ACK (``deliver_wake`` raises when it was not accepted)."""
    from gateway.wake import deliver_wake

    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', SOURCE_USER)
    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.wait_for_gateway_admission = True
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='wake-optin')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='wake-chat', chat_type='dm', user_id=SOURCE_USER)
    started, finish = asyncio.Event(), asyncio.Event()

    async def turn(event, source, quick_key, run_generation):
        started.set()
        await finish.wait()
        execution_result.get()['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    try:
        wake = asyncio.create_task(deliver_wake(adapter, source=source, text='[Kanban task completed] x'))
        await asyncio.wait_for(started.wait(), 10)
        done, _ = await asyncio.wait({wake}, timeout=2.0)
        assert wake in done, 'the wake waited for the whole turn instead of being scheduled'
        wake.result()
    finally:
        finish.set()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_cancelling_the_admission_wait_never_cancels_or_loses_the_input(tmp_path, monkeypatch):
    """Finding D: cancelling the adapter's wait (transport timeout, shutdown) leaves the spawned
    task independent: the input is still admitted once, and the wait never turns into ACK."""
    from gateway import session_finite

    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', SOURCE_USER)
    executed = []

    async def execute(auth, ref, row):
        executed.append(row['request_id'])
        return 'ok'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)

    entered, release = _hold_capture(monkeypatch)
    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.wait_for_gateway_admission = True
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='idle-cancel')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='cancel-chat', chat_type='dm', user_id=SOURCE_USER)
    clip = tmp_path / 'clip.mp4'
    clip.write_bytes(b'video-bytes' * 100)
    try:
        video = MessageEvent(text='', message_type=MessageType.VIDEO, source=source, message_id='c1',
                             media_urls=[str(clip)], media_types=['video/mp4'])
        waiting = asyncio.create_task(adapter.handle_message(video))
        assert await asyncio.to_thread(entered.wait, 5)
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        release.set()
        await async_wait_until(lambda: executed.count('c1') == 1, timeout=15, what='the input still runs once')
        await async_wait_until(lambda: video.gateway_status == 'ACK', timeout=15,
                               what='the verdict settles outside the cancelled wait')
        assert executed == ['c1']
    finally:
        release.set()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_idle_command_on_an_opted_in_adapter_acks_once_it_ran(tmp_path, monkeypatch):
    """An idle command is dispatched and answered by its task: the opt-in wait settles on that
    consumed effect (never on task completion, which a refusal also reaches), ACK follows the run,
    and the command runs exactly once."""
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', SOURCE_USER)
    monkeypatch.setattr(chat_mute, 'get_process_hermes_home', lambda: tmp_path)
    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.wait_for_gateway_admission = True
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='idle-cmd')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='idle-cmd-chat', chat_type='dm', user_id=SOURCE_USER)
    try:
        mute = MessageEvent(text='/mute', source=source, message_id='m1')
        await adapter.handle_message(mute)
        assert (mute.gateway_status, mute.gateway_drop_reason) == ('ACK', None)
        assert chat_mute.is_muted(runner._voice_key_for_source(source))
        await async_wait_until(lambda: len([text for text in adapter.sent if text]) == 1, timeout=10,
                               what='the command confirmation')
    finally:
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_queue_and_steer_overflow_retry_like_text_on_an_opted_in_adapter(monkeypatch):
    """P1: ``/queue <payload>`` and ``/steer <payload>`` become FIFO turns on the idle path (the
    dispatcher strips the prefix), so a full queue must not ACK them: RETRY, no row, and the same
    GUID admitted exactly once after the drain — the transport retires on nothing else."""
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
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='cmd-full')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='cmd-full-chat', chat_type='dm', user_id=SOURCE_USER)
    try:
        with monkeypatch.context() as m:
            m.setattr(authority, '_schedule', lambda ref: None)  # drain stopped: rows stay queued
            for i in range(ADMISSION_QUEUE_MAX):
                seed = MessageEvent(text=f'seed {i}', source=source, message_id=f'seed-{i}')
                await authority.admit_native(seed)
            for text, mid in (('/queue overflow', 'q1'), ('/steer overflow', 's1')):
                event = MessageEvent(text=text, source=source, message_id=mid)
                await adapter.handle_message(event)
                assert (event.gateway_status, event.gateway_drop_reason) == ('RETRY', None), text
                assert any('Too many messages' in sent for sent in adapter.sent), adapter.sent

        from gateway.session_contract import SessionRef
        for sid in list(authority.sessions):  # the refusals' own wake was stubbed too: start the drain
            authority._schedule(SessionRef(authority.profile_id, sid))
        await async_wait_until(lambda: len(executed) == ADMISSION_QUEUE_MAX, timeout=15,
                               what='the full FIFO to drain')
        assert 'q1' not in executed and 's1' not in executed, 'a command turn ran although it was refused'

        retries = [MessageEvent(text='/queue overflow', source=source, message_id='q1'),
                   MessageEvent(text='/steer overflow', source=source, message_id='s1')]
        for retry in retries:
            await adapter.handle_message(retry)
            assert (retry.gateway_status, retry.gateway_drop_reason) == ('ACK', None), retry.text
        await async_wait_until(lambda: executed.count('q1') == 1 and executed.count('s1') == 1, timeout=15,
                               what='both retried command turns run exactly once')
    finally:
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_rewrite_into_an_idle_command_acks_the_consumed_effect(tmp_path, monkeypatch):
    """P1: plain text enters the idle wait, a ``pre_gateway_dispatch`` rewrite turns it into
    ``/mute``. The command ran, so the receipt must be ACK on the transport's own event — RETRY
    after an executed effect makes a polling transport replay the GUID and toggle the mute off."""
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', SOURCE_USER)
    monkeypatch.setattr(chat_mute, 'get_process_hermes_home', lambda: tmp_path)

    async def rewrite(name, **kwargs):
        return [{'action': 'rewrite', 'text': '/mute'}] if name == 'pre_gateway_dispatch' else []
    monkeypatch.setattr('hermes_cli.plugins.ainvoke_hook', rewrite)

    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.wait_for_gateway_admission = True
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='rewrite-cmd')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='rewrite-chat', chat_type='dm', user_id=SOURCE_USER)
    key = runner._voice_key_for_source(source)
    try:
        event = MessageEvent(text='please mute this chat', source=source, message_id='m1')
        await adapter.handle_message(event)
        assert (event.gateway_status, event.gateway_drop_reason) == ('ACK', None)
        assert chat_mute.is_muted(key)
        await async_wait_until(lambda: len([text for text in adapter.sent if text]) == 1, timeout=10,
                               what='the mute confirmation')
        # The hazard ACK retires: a replay of the same GUID (what a transport does on RETRY) toggles off.
        await adapter.handle_message(MessageEvent(text='please mute this chat', source=source, message_id='m1'))
        assert not chat_mute.is_muted(key)
    finally:
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_stop_cancelling_a_pending_idle_admission_drops_the_input(tmp_path, monkeypatch):
    """Review finding: an accepted /stop while the idle input still captures/admits cancels the
    processing task before any verdict. RETRY would let a poller replay input the user stopped;
    the transport must see DROP/stale_generation instead."""
    from gateway import session_finite

    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', SOURCE_USER)
    executed = []

    async def execute(auth, ref, row):
        executed.append(row['request_id'])
        return 'ok'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)

    entered, release = _hold_capture(monkeypatch)
    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.wait_for_gateway_admission = True
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='stop-pending')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='stop-pending-chat', chat_type='dm', user_id=SOURCE_USER)
    clip = tmp_path / 'clip.mp4'
    clip.write_bytes(b'video-bytes' * 100)
    try:
        video = MessageEvent(text='', message_type=MessageType.VIDEO, source=source, message_id='s1',
                             media_urls=[str(clip)], media_types=['video/mp4'])
        waiting = asyncio.create_task(adapter.handle_message(video))
        assert await asyncio.to_thread(entered.wait, 5)
        stop = MessageEvent(text='/stop', source=source, message_id='stop1')
        await adapter.handle_message(stop)
        assert (stop.gateway_status, stop.gateway_drop_reason) == ('ACK', None)
        release.set()
        await asyncio.wait_for(waiting, 15)
        assert (video.gateway_status, video.gateway_drop_reason) == ('DROP', 'stale_generation')
        assert 's1' not in executed, 'the stopped input ran anyway'
    finally:
        release.set()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_drain_refusing_an_idle_slash_command_stays_retry(monkeypatch):
    """Review finding: the drain gate's refusal notice is not a consumed effect. An idle
    /queue <payload> during a restart drain stays RETRY, like the same payload as plain text and
    like queue_full — nothing ran, so the transport may offer it again."""
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', SOURCE_USER)

    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.wait_for_gateway_admission = True
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='drain-refusal')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='drain-chat', chat_type='dm', user_id=SOURCE_USER)
    try:
        runner._draining = True
        command = MessageEvent(text='/queue hello', source=source, message_id='d1')
        await adapter.handle_message(command)
        assert (command.gateway_status, command.gateway_drop_reason) == ('RETRY', None)
        text = MessageEvent(text='hello', source=source, message_id='d2')
        await adapter.handle_message(text)
        assert (text.gateway_status, text.gateway_drop_reason) == ('RETRY', None)
        assert sum('not accepting new work' in str(sent) for sent in adapter.sent) == 2, adapter.sent
    finally:
        runner._draining = False
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_fenced_command_turn_drops_instead_of_retrying(monkeypatch):
    """Review finding: a FIFO-bound command turn (``_fifo_only``) that an accepted /stop or /new
    fenced before admission recorded nothing, so the opt-in transport saw RETRY and could replay
    the stopped payload. It drops as stale_generation, like the burst-fenced input."""
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', SOURCE_USER)

    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.wait_for_gateway_admission = True
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='fenced-turn')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='fenced-chat', chat_type='dm', user_id=SOURCE_USER)
    calls = []

    def epochs(key):  # the epoch the command arrived under, then the fenced route's
        calls.append(key)
        return 0 if len(calls) == 1 else 1
    monkeypatch.setattr(runner, '_route_stop_epoch', epochs)
    try:
        turn = MessageEvent(text='/queue hello', source=source, message_id='f1')
        await adapter.handle_message(turn)
        assert (turn.gateway_status, turn.gateway_drop_reason) == ('DROP', 'stale_generation')
        assert _rows(authority) == [], _rows(authority)
    finally:
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_command_in_the_core_busy_lane_acks_after_it_ran(tmp_path, monkeypatch):
    """Review finding E: the adapter's guard is free while the core still runs a turn (a drained
    row, a pending sentinel). An idle-routed /mute then lands in the runner's busy slash lane; the
    effect ran and its reply is the answer, so the opt-in wait must settle ACK — RETRY would make
    a poller replay the GUID and toggle the mute back off."""
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', SOURCE_USER)
    monkeypatch.setattr(chat_mute, 'get_process_hermes_home', lambda: tmp_path)

    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.wait_for_gateway_admission = True
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='busy-lane')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='busy-lane-chat', chat_type='dm', user_id=SOURCE_USER)
    key = runner._session_key_for_source(source)
    state = runner._session_state(key)
    state.turn.agent = object()  # the core runs a turn; no adapter guard holds this session
    state.turn.started_ts = time.time()
    try:
        assert key not in adapter._active_sessions
        mute = MessageEvent(text='/mute', source=source, message_id='m1')
        await adapter.handle_message(mute)
        assert (mute.gateway_status, mute.gateway_drop_reason) == ('ACK', None)
        assert chat_mute.is_muted(runner._voice_key_for_source(source))
        await async_wait_until(lambda: len([text for text in adapter.sent if text]) == 1, timeout=10,
                               what='the mute confirmation')
    finally:
        state.turn.agent = None
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_new_turn_gates_refusing_an_in_process_turn_stay_retry(monkeypatch):
    """Review finding G: the external-drain gate and max_concurrent_sessions sit before the
    in-process turn is claimed. Their refusal notices mean "nothing ran, try later": the opt-in
    transport must see RETRY, not an ACK recorded before the gates."""
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', SOURCE_USER)

    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.wait_for_gateway_admission = True
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='turn-gates')
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id='turn-gates-chat', chat_type='dm', user_id=SOURCE_USER)
    try:
        monkeypatch.setattr(runner, '_external_drain_active', True)
        drained = MessageEvent(text='/queue /x', source=source, message_id='g1')
        await adapter.handle_message(drained)
        assert (drained.gateway_status, drained.gateway_drop_reason) == ('RETRY', None)
        monkeypatch.setattr(runner, '_external_drain_active', False)
        monkeypatch.setattr(runner, '_claim_active_session_slot', lambda key, src: (None, 'session limit reached'))
        limited = MessageEvent(text='/queue /x', source=source, message_id='g2')
        await adapter.handle_message(limited)
        assert (limited.gateway_status, limited.gateway_drop_reason) == ('RETRY', None)
        assert _rows(authority) == [], _rows(authority)
    finally:
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)



async def _matrix_setup(lane, monkeypatch, instance):
    """Runner/adapter/authority for a receipt-matrix lane, plus the running turn helper.

    Lanes: ``idle`` (nothing running), ``adapter-busy`` (a turn runs through the adapter guard)
    and ``core-busy`` (the same turn, adapter guard free — a drained row / pending sentinel).
    """
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', SOURCE_USER)
    runner = GatewayRunner(GatewayConfig())
    adapter = Adapter()
    adapter.wait_for_gateway_admission = True
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id=instance)
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id=instance, chat_type='dm', user_id=SOURCE_USER)
    key = runner._session_key_for_source(source)
    seen, running, finish = [], asyncio.Event(), asyncio.Event()

    async def turn(event, source, quick_key, run_generation):
        seen.append(event.message_id)
        if event.message_id == 'A':
            running.set()
            await finish.wait()
        execution_result.get()['result'] = {'final_response': f'ok-{event.message_id}', 'messages': []}
        return f'ok-{event.message_id}'
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)
    if lane != 'idle':
        await adapter.handle_message(MessageEvent(text='A', source=source, message_id='A'))
        await asyncio.wait_for(running.wait(), 10)
        if lane == 'core-busy':  # the adapter guard is free while the core still runs the turn
            adapter._active_sessions.pop(key, None)
            adapter._session_tasks.pop(key, None)
    return runner, adapter, authority, source, key, seen, finish


@pytest.mark.asyncio
@pytest.mark.parametrize('lane', ['idle', 'adapter-busy', 'core-busy'])
@pytest.mark.parametrize('text', ['/queue overflow', '/steer overflow'])
async def test_command_payload_on_a_full_fifo_retries_in_every_lane(lane, text, monkeypatch):
    """Review matrix: a command payload that becomes a FIFO turn (``/queue``/``/steer``) settles
    on the FIFO verdict in every lane. A full FIFO refuses the turn: the command event stays
    RETRY (a replay after the drain runs it once), never an ACK for a turn that never committed."""
    from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX

    _runner, adapter, authority, source, _key, seen, finish = await _matrix_setup(lane, monkeypatch, f'm-full-{lane}')
    try:
        if lane == 'idle':
            with monkeypatch.context() as m:
                m.setattr(authority, '_schedule', lambda ref: None)  # drain stopped: rows stay queued
                for i in range(ADMISSION_QUEUE_MAX):
                    await authority.admit_native(MessageEvent(text=f'seed {i}', source=source, message_id=f's{i}'))
                event = MessageEvent(text=text, source=source, message_id='q1')
                await adapter.handle_message(event)
                assert (event.gateway_status, event.gateway_drop_reason) == ('RETRY', None), text
            from gateway.session_contract import SessionRef
            for sid in list(authority.sessions):
                authority._schedule(SessionRef(authority.profile_id, sid))
        else:
            for i in range(ADMISSION_QUEUE_MAX):  # the running turn keeps the drain busy: rows queue
                await authority.admit_native(MessageEvent(text=f'seed {i}', source=source, message_id=f's{i}'))
            event = MessageEvent(text=text, source=source, message_id='q1')
            await adapter.handle_message(event)
            assert (event.gateway_status, event.gateway_drop_reason) == ('RETRY', None), text
            finish.set()  # the running turn ends; the drain proceeds
        await async_wait_until(lambda: 's0' in seen and f's{ADMISSION_QUEUE_MAX - 1}' in seen, timeout=20,
                               what='the full FIFO to drain')
        assert 'q1' not in seen, 'the refused payload turn ran anyway'
        retry = MessageEvent(text=text, source=source, message_id='q1')
        await adapter.handle_message(retry)
        assert (retry.gateway_status, retry.gateway_drop_reason) == ('ACK', None), text
        await async_wait_until(lambda: seen.count('q1') == 1, timeout=20, what='the retried payload runs once')
    finally:
        finish.set()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize('lane', ['idle', 'adapter-busy', 'core-busy'])
@pytest.mark.parametrize('text', ['/queue queued text', '/steer queued text'])
async def test_command_payload_turn_acks_in_every_lane(lane, text, monkeypatch):
    """Review matrix: an admitted ``/queue``/``/steer`` payload turn ACKs its command event in
    every lane (idle, adapter busy, core busy with the adapter guard free)."""
    _runner, adapter, authority, source, _key, seen, finish = await _matrix_setup(lane, monkeypatch, f'm-ack-{lane}')
    try:
        event = MessageEvent(text=text, source=source, message_id='t1')
        await adapter.handle_message(event)
        assert (event.gateway_status, event.gateway_drop_reason) == ('ACK', None), text
        finish.set()
        await async_wait_until(lambda: seen.count('t1') == 1, timeout=20, what='the payload turn runs once')
    finally:
        finish.set()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_retry_flag_propagates_through_a_rewrite_to_the_transport_event(monkeypatch):
    """Review follow-up: a transient refusal (``_gateway_retry``) must reach the transport's own
    event through a plugin rewrite — otherwise the inline reply path accepts the root and a
    refused ``/queue`` payload turn turns into a false ACK on an opted-in adapter."""
    from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX

    async def rewrite(name, **kwargs):
        if name == 'pre_gateway_dispatch' and kwargs['event'].text == 'please queue it':
            return [{'action': 'rewrite', 'text': '/queue payload'}]
        return []
    monkeypatch.setattr('hermes_cli.plugins.ainvoke_hook', rewrite)

    _runner, adapter, authority, source, _key, _seen, finish = await _matrix_setup(
        'adapter-busy', monkeypatch, 'rewrite-retry')
    try:
        for i in range(ADMISSION_QUEUE_MAX):  # the running turn keeps the drain busy: full queue
            await authority.admit_native(MessageEvent(text=f'seed {i}', source=source, message_id=f's{i}'))
        event = MessageEvent(text='please queue it', source=source, message_id='r1')
        await adapter.handle_message(event)
        assert (event.gateway_status, event.gateway_drop_reason) == ('RETRY', None)
        finish.set()
    finally:
        finish.set()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_busy_command_rewritten_to_text_retries_on_a_full_fifo(monkeypatch):
    """cuuush finding 1: in a busy chat a plugin rewrites ``/status`` into plain text; the
    follow-up meets the authority FIFO. Full → the command event stays RETRY (a refusal notice is
    not an admission), and the same message offered again after the drain runs exactly once."""
    from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX

    async def rewrite(name, **kwargs):
        if name == 'pre_gateway_dispatch' and kwargs['event'].text == '/status':
            return [{'action': 'rewrite', 'text': 'two'}]
        return []
    monkeypatch.setattr('hermes_cli.plugins.ainvoke_hook', rewrite)

    _runner, adapter, authority, source, _key, seen, finish = await _matrix_setup(
        'adapter-busy', monkeypatch, 'rewrite-busy-full')
    try:
        for i in range(ADMISSION_QUEUE_MAX):  # the running turn keeps the drain busy: full queue
            await authority.admit_native(MessageEvent(text=f'seed {i}', source=source, message_id=f's{i}'))
        event = MessageEvent(text='/status', source=source, message_id='w1')
        await asyncio.wait_for(adapter.handle_message(event), 10)
        assert (event.gateway_status, event.gateway_drop_reason) == ('RETRY', None)
        assert any('Too many messages' in str(text) for text in adapter.sent), adapter.sent
        finish.set()
        await async_wait_until(lambda: f's{ADMISSION_QUEUE_MAX - 1}' in seen, timeout=20, what='the FIFO to drain')
        assert 'w1' not in seen, 'the refused follow-up ran anyway'
        retry = MessageEvent(text='/status', source=source, message_id='w1')
        await asyncio.wait_for(adapter.handle_message(retry), 10)
        assert (retry.gateway_status, retry.gateway_drop_reason) == ('ACK', None)
        await async_wait_until(lambda: seen.count('w1') == 1, timeout=20, what='the follow-up runs once')
    finally:
        finish.set()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_busy_command_rewritten_to_text_settles_at_commit_not_turn_end(monkeypatch):
    """cuuush finding 2: with room the follow-up commits, but the transport's ``handle_message``
    must return at that commit — not when the running turn ends. The queued turn's reply is then
    delivered by the drain (exactly once)."""
    async def rewrite(name, **kwargs):
        if name == 'pre_gateway_dispatch' and kwargs['event'].text == '/status':
            return [{'action': 'rewrite', 'text': 'two'}]
        return []
    monkeypatch.setattr('hermes_cli.plugins.ainvoke_hook', rewrite)

    _runner, adapter, authority, source, _key, seen, finish = await _matrix_setup(
        'adapter-busy', monkeypatch, 'rewrite-busy-room')
    try:
        event = MessageEvent(text='/status', source=source, message_id='w2')
        await asyncio.wait_for(adapter.handle_message(event), 5)  # before the fix: waits for finish
        assert not finish.is_set(), 'handle_message returned only after the running turn ended'
        assert 'w2' not in seen, 'the follow-up ran while the first turn still holds the session'
        assert (event.gateway_status, event.gateway_drop_reason) == ('ACK', None)
        [row] = [r for r in _rows(authority) if r['request_id'] == 'w2']
        assert getattr(row['status'], 'value', row['status']) == 'queued'
        finish.set()
        await async_wait_until(lambda: seen.count('w2') == 1, timeout=20, what='the follow-up turn runs once')
        await async_wait_until(lambda: adapter.sent.count('ok-w2') == 1, timeout=20,
                               what='the queued turn reply once')
        await async_wait_until(lambda: not authority.pending_deliveries, timeout=20, what='delivery settled')
        assert adapter.sent.count('ok-w2') == 1, adapter.sent  # a second delivery would show up here
    finally:
        finish.set()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_busy_command_rewritten_into_a_queued_command_runs_once(monkeypatch):
    """The other rewrite direction in a busy chat: ``/status`` becomes ``/queue <payload>``.
    The command lane hands the turn to shared busy dispatch; the command ACKs, the payload runs
    once after the running turn, and its reply is delivered once."""
    async def rewrite(name, **kwargs):
        if name == 'pre_gateway_dispatch' and kwargs['event'].text == '/status':
            return [{'action': 'rewrite', 'text': '/queue payload text'}]
        return []
    monkeypatch.setattr('hermes_cli.plugins.ainvoke_hook', rewrite)

    _runner, adapter, authority, source, _key, seen, finish = await _matrix_setup(
        'adapter-busy', monkeypatch, 'rewrite-busy-queue')
    try:
        event = MessageEvent(text='/status', source=source, message_id='w3')
        await asyncio.wait_for(adapter.handle_message(event), 5)
        assert (event.gateway_status, event.gateway_drop_reason) == ('ACK', None)
        finish.set()
        await async_wait_until(lambda: seen.count('w3') == 1, timeout=20, what='the queued command turn runs once')
        await async_wait_until(lambda: adapter.sent.count('ok-w3') == 1, timeout=20,
                               what='the queued command reply once')
        await async_wait_until(lambda: not authority.pending_deliveries, timeout=20, what='delivery settled')
        assert adapter.sent.count('ok-w3') == 1, adapter.sent
    finally:
        finish.set()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_busy_rewrite_refused_by_draining_stays_retry(monkeypatch):
    """A draining authority refusing the rewritten busy follow-up returns its notice, and the
    refusal is marked transient: the inline caller stays RETRY, never ACK."""
    from persistence.core.errors import AuthorityRefusal

    async def rewrite(name, **kwargs):
        if name == 'pre_gateway_dispatch' and kwargs['event'].text == '/status':
            return [{'action': 'rewrite', 'text': 'two'}]
        return []
    monkeypatch.setattr('hermes_cli.plugins.ainvoke_hook', rewrite)

    runner, adapter, authority, source, _key, _seen, finish = await _matrix_setup(
        'adapter-busy', monkeypatch, 'rewrite-busy-draining')
    try:
        runner._draining = True

        async def refuse(event):
            raise AuthorityRefusal('runtime_draining')
        monkeypatch.setattr(authority, 'admit_native', refuse)
        event = MessageEvent(text='/status', source=source, message_id='w4')
        await asyncio.wait_for(adapter.handle_message(event), 5)
        assert (event.gateway_status, event.gateway_drop_reason) == ('RETRY', None)
        assert any('not accepting new work' in str(text) for text in adapter.sent), adapter.sent
    finally:
        runner._draining = False
        finish.set()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


def test_gateway_status_prefers_a_transient_refusal_over_a_stale_accept():
    """A transient refusal can never be masked by an earlier accept on the same event."""
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='c1', chat_type='dm', user_id=SOURCE_USER)
    event = MessageEvent(text='hello', source=source, message_id='s1')
    event._gateway_accept()
    event._gateway_retry_later()
    assert (event.gateway_status, event.gateway_drop_reason) == ('RETRY', None)
    dropped = MessageEvent(text='hello', source=source, message_id='s2')
    dropped._gateway_drop('muted')
    dropped._gateway_retry_later()
    assert (dropped.gateway_status, dropped.gateway_drop_reason) == ('DROP', 'muted')


@pytest.mark.asyncio
async def test_a_reoffered_event_resets_the_transient_refusal_flag(monkeypatch):
    """Review follow-up: ``handle_message`` resets the disposition fields per delivery — the
    transient ``_gateway_retry`` too. A transport re-offering the same event object after a RETRY
    must not stay poisoned (it would never accept the command again)."""
    _runner, adapter, authority, source, _key, _seen, finish = await _matrix_setup(
        'adapter-busy', monkeypatch, 'retry-reset')
    try:
        event = MessageEvent(text='/mute', source=source, message_id='z1')
        event._gateway_retry = True  # left over from an earlier transient refusal of this object
        await adapter.handle_message(event)
        assert (event.gateway_status, event.gateway_drop_reason) == ('ACK', None)
    finally:
        finish.set()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_opt_in_adapter_waits_for_the_queued_command_turn_to_commit(monkeypatch):
    """Review follow-up: ``dispatch_shared_busy`` may return at the FIFO position reservation,
    before the verdict. An opted-in adapter's command receipt follows the final verdict, so the
    queued command turn is dispatched with ``durable=True``."""
    import gateway.session_ingress as ingress

    calls = []
    real = ingress.dispatch_shared_busy

    async def spy(adapter, event, session_key, **kw):
        calls.append(kw)
        return await real(adapter, event, session_key, **kw)
    monkeypatch.setattr(ingress, 'dispatch_shared_busy', spy)

    _runner, adapter, authority, source, _key, seen, finish = await _matrix_setup(
        'core-busy', monkeypatch, 'durable-queue')
    try:
        event = MessageEvent(text='/queue queued text', source=source, message_id='t1')
        await adapter.handle_message(event)
        assert (event.gateway_status, event.gateway_drop_reason) == ('ACK', None)
        assert calls and calls[0].get('durable') is True, calls
        finish.set()
        await async_wait_until(lambda: seen.count('t1') == 1, timeout=20, what='the payload turn runs once')
    finally:
        finish.set()
        await adapter.cancel_background_tasks()
        close_stores_under(authority.persistence.scope.profile_dir)


def test_transient_refusal_reaches_the_transport_through_a_plugin_rewrite():
    """Review follow-up: the transient refusal flag is disposition state like its siblings, so it
    propagates over ``_rewritten_from`` to the transport's own event — and an effect ACK on the
    root never overrides it."""
    from gateway.session_ingress import ack_idle_effect, record_command_receipt

    source = SessionSource(platform=Platform.TELEGRAM, chat_id='c1', chat_type='dm', user_id=SOURCE_USER)
    root = MessageEvent(text='please queue', source=source, message_id='m1')
    copy = dataclasses.replace(root, text='/queue payload')
    copy._rewritten_from = root
    turn = MessageEvent(text='payload', source=source, message_id='m1')  # refused: no accept, no drop
    assert record_command_receipt(copy, turn) is True
    assert root._gateway_retry is True
    ack_idle_effect(root)
    assert (root.gateway_status, root.gateway_drop_reason) == ('RETRY', None)
