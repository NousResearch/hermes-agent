"""The first inbound after a gateway restart is not refused when it is the provider's redelivery.

A messaging provider redelivers an event whose ACK was lost (Slack retries an event the stalled
gateway never acknowledged; a watchdog restart drops the in-memory dedupe). The redelivery carries the
same provider message id, so it is the same admission, but a native adapter stamps it with its own
local arrival time (``MessageEvent.timestamp`` defaults to now) and the first reply per thread in a
fresh process re-hydrates the thread history (``channel_context``). Both are in the admission's
payload, so main refused the redelivery ``admission_conflict`` (ADMITTED_REQUEST_CONFLICT): the chat got
a generic error (or, with warnings suppressed, nothing) instead of its answer or the pause notice.

The committed row stays the one exactly-once identity: a redelivery that differs only in those
gateway-derived fields resolves to it (as ``reconcile_native_retry`` already does for re-downloaded
media), and changed user content under the same id still conflicts, now with a visible reply.
Real GatewayRunner + SessionAuthority + SQLite, two owner epochs; the transport is stubbed.
"""
import asyncio
from datetime import datetime, timedelta

import pytest

MESSAGE_ID = '1730000000.000100'


async def _gateway(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.run import GatewayRunner
    from gateway.session_ingress_context import register_transport_home
    from tests.gateway.test_command_bypass_active_session import _StubAdapter
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', '42')
    monkeypatch.setattr('gateway.run._hermes_home', tmp_path)
    monkeypatch.setattr('hermes_state.DEFAULT_DB_PATH', tmp_path / 'state.db')
    runner = GatewayRunner(GatewayConfig(multiplex_profiles=False, sessions_dir=tmp_path / 'sessions'))
    adapter = _StubAdapter(PlatformConfig(enabled=True, token='fixture', typing_indicator=False), Platform.TELEGRAM)
    sent, calls = [], []

    async def send(chat_id, content, **kwargs):
        sent.append(content)
        return SendResult(success=True, message_id=str(len(sent)))
    monkeypatch.setattr(adapter, 'send', send)

    async def run_agent(**kwargs):
        calls.append(kwargs.get('message'))
        return {'final_response': 'the answer', 'messages': [], 'tools': [], 'history_offset': 0,
                'last_prompt_tokens': 0}
    runner._run_agent = run_agent
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    register_transport_home(runner, None, tmp_path)
    return runner, adapter, sent, calls


def _wire(runner, adapter):
    # As at startup: the authority exists before the adapters are wired, so the primary handler is
    # the shared runtime's (``_make_default_profile_message_handler`` binds the native callback).
    runner._wire_adapter_handlers(adapter)


async def _settled(adapter, sent, calls, *, want):
    for _ in range(200):
        await asyncio.sleep(0.05)  # health: allow HX013 -- polls the adapter's background turn to quiesce
        if not adapter._background_tasks and not adapter._session_tasks and want():
            break
    await asyncio.sleep(0.2)  # health: allow HX013 -- a late duplicate send would land here


async def _admitted_before_crash(runner, adapter, *, started, **event_fields):
    """Owner 1 commits the delivery (and, when ``started``, claims it) and dies before answering."""
    from gateway.platforms.event import MessageEvent
    from gateway.session_authority import initialize_session_authority
    from gateway.session_ingress_context import native_callback
    from hermes_constants import get_hermes_home
    source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42', thread_id='T1')
    first = await initialize_session_authority(runner, profile_id=str(get_hermes_home()), instance_id='before-crash')
    first._schedule = lambda ref: None  # the crash: its drain never ran
    original = MessageEvent(text='hello', source=source, message_id=MESSAGE_ID,
                            timestamp=datetime.now() - timedelta(seconds=40), **event_fields)
    with native_callback(runner, original, get_hermes_home()):
        receipt = await first.admit_native(original)
    if started:
        first.persistence.admissions.claim(epoch=first.epoch, session_id=receipt.ref.session_id)
    return source, receipt


async def _restart(runner):
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_authority import initialize_session_authority
    from hermes_constants import get_hermes_home
    second = await initialize_session_authority(runner, profile_id=str(get_hermes_home()), instance_id='after-restart')
    await recover_profile_native_sessions(runner, second)
    _wire(runner, runner.adapters[next(iter(runner.adapters))])
    return second


@pytest.mark.asyncio
@pytest.mark.parametrize('rehydrated', [False, True], ids=['arrival-time', 'arrival-time-and-thread-context'])
async def test_redelivery_after_restart_is_answered_once_not_refused(tmp_path, monkeypatch, rehydrated):
    from gateway.platforms.event import MessageEvent
    from gateway.session_authority import admission_row
    runner, adapter, sent, calls = await _gateway(tmp_path, monkeypatch)
    source, receipt = await _admitted_before_crash(runner, adapter, started=False)
    try:
        second = await _restart(runner)
        # The provider's redelivery: same message id and text, this process's own arrival time and,
        # for the first reply of a thread in a fresh process, the re-fetched thread history.
        await adapter.handle_message(MessageEvent(
            text='hello', source=source, message_id=MESSAGE_ID,
            channel_context='[thread history fetched after the restart]' if rehydrated else None))
        await _settled(adapter, sent, calls, want=lambda: 'the answer' in sent)
        rows = [admission_row(row) for row in second.persistence.admissions.list(
            session_id=receipt.ref.session_id, pending_only=False)]
    finally:
        runner.session_store.close_all_db_handles()
    replies = [text for text in sent if 'home channel' not in text]  # the first-contact /sethome tip is not a reply
    assert replies == ['the answer'], 'the redelivery must be answered once, with no refusal beside it'
    assert calls == ['hello'], 'the message must run exactly once'
    assert [(row['request_id'], row['status']) for row in rows] == [(MESSAGE_ID, 'terminal')]


@pytest.mark.asyncio
async def test_redelivery_of_a_turn_lost_mid_run_is_told_once_and_never_paused(tmp_path, monkeypatch):
    """Killed mid-turn: the turn is never replayed (GW-10). The redelivery is that admission, a chat
    message: it settles interrupted and the chat is told once, never paused (#164405)."""
    from gateway.platforms.event import MessageEvent
    from gateway.session_authority import admission_row
    runner, adapter, sent, calls = await _gateway(tmp_path, monkeypatch)
    source, receipt = await _admitted_before_crash(runner, adapter, started=True)
    try:
        second = await _restart(runner)
        await adapter.handle_message(MessageEvent(text='hello', source=source, message_id=MESSAGE_ID))
        await _settled(adapter, sent, calls, want=lambda: bool(sent))
        rows = [admission_row(row) for row in second.persistence.admissions.list(
            session_id=receipt.ref.session_id, pending_only=False)]
    finally:
        runner.session_store.close_all_db_handles()
    assert calls == [], 'a turn lost mid-run is never replayed'
    # The lost chat turn settles at recovery and the chat is told (#164405); the redelivery adds nothing.
    assert [(row['status'], row['outcome']) for row in rows] == [('terminal', 'interrupted')]
    assert len(sent) == 1 and 'not be run again' in sent[0], sent
    assert not [text for text in sent if '/discard' in text], sent


@pytest.mark.asyncio
async def test_a_drain_refused_by_a_turn_boot_already_settled_runs_the_follower(tmp_path, monkeypatch):
    """The drain is refused ``unknown_execution`` by the lost turn; boot (with the redelivery) settles
    it before the drain looks again. That refusal is stale: the drain re-reads and claims, so the
    follower runs and the chat is never told to /discard (#164405)."""
    import sys
    from gateway.platforms.event import MessageEvent
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_authority import admission_row, initialize_session_authority
    runner, adapter, sent, calls = await _gateway(tmp_path, monkeypatch)
    source, receipt = await _admitted_before_crash(runner, adapter, started=True)
    sid = receipt.ref.session_id
    try:
        booted = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='booted')
        _wire(runner, adapter)
        hop, parked, release = asyncio.to_thread, asyncio.Event(), asyncio.Event()

        async def drain_reads_late(func, *args, **kwargs):
            # The live drain, refused by the lost turn, yields before it reads the session's rows.
            caller = sys._getframe(1).f_code.co_name, sys._getframe(2).f_code.co_name
            drain = ('_claim_with_retry', 'unknown_refusal_cleared')
            if caller[0] == 'settle_unattended_unknown' and caller[1] in drain and not parked.is_set():
                parked.set()
                await asyncio.wait_for(release.wait(), 8)
            return await hop(func, *args, **kwargs)
        monkeypatch.setattr(asyncio, 'to_thread', drain_reads_late)
        await adapter.handle_message(MessageEvent(text='FOLLOWUP', source=source, message_id='new inbound'))
        await asyncio.wait_for(parked.wait(), 8)
        await asyncio.gather(recover_profile_native_sessions(runner, booted),
                             adapter._message_handler(MessageEvent(text='hello', source=source, message_id=MESSAGE_ID)))
        await asyncio.gather(*getattr(booted, 'lost_turn_notices', ()))
        release.set()
        await asyncio.wait_for(booted.sessions[sid].task, 8)
        await _settled(adapter, sent, calls, want=lambda: 'the answer' in sent)
        rows = [admission_row(row) for row in booted.persistence.admissions.list(session_id=sid, pending_only=False)]
    finally:
        runner.session_store.close_all_db_handles()
    assert calls == ['FOLLOWUP'], 'the follower runs; the lost turn is never replayed'
    assert [(row['status'], row['outcome']) for row in rows] == [('terminal', 'interrupted'), ('terminal', 'completed')]
    assert not [text for text in sent if '/discard' in text], sent
    assert len([text for text in sent if 'not be run again' in text]) == 1 and 'the answer' in sent, sent


@pytest.mark.asyncio
async def test_changed_content_under_an_admitted_id_still_conflicts_and_says_so(tmp_path, monkeypatch):
    """Exactly-once is unchanged: other user content under the same provider id is not this
    admission. It is still refused, and the chat is told why instead of a generic turn error."""
    from gateway.platforms.event import MessageEvent
    from gateway.session_authority import admission_row
    runner, adapter, sent, calls = await _gateway(tmp_path, monkeypatch)
    source, receipt = await _admitted_before_crash(runner, adapter, started=False)
    try:
        second = await _restart(runner)
        await _settled(adapter, sent, calls, want=lambda: 'the answer' in sent)  # the committed row runs
        await adapter.handle_message(MessageEvent(text='a different message', source=source, message_id=MESSAGE_ID))
        await _settled(adapter, sent, calls, want=lambda: len(sent) >= 2)
        rows = [admission_row(row) for row in second.persistence.admissions.list(
            session_id=receipt.ref.session_id, pending_only=False)]
    finally:
        runner.session_store.close_all_db_handles()
    assert calls == ['hello']
    assert [row['payload']['text'] for row in rows] == ['hello']
    refusal = [text for text in sent if text != 'the answer' and 'home channel' not in text]
    assert len(refusal) == 1 and 'already received' in refusal[0] and 'RuntimeStoreError' not in refusal[0], sent
