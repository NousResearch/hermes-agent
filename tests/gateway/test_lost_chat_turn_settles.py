"""A chat message whose turn was lost in a crash settles, its chat is told once, and the chat keeps going (#164405, #166028).

The turn's side effects are unknown, so it is never re-run; but pausing the chat behind it only
made the bot look dead until someone ran /discard. Real runner, authority and SQLite through the
production boot path (``recover_profile_native_sessions``); the Telegram transport is stubbed.
"""
import asyncio
from contextlib import asynccontextmanager

import pytest

STOPPED = 'restarted before it finished your last message'


@asynccontextmanager
async def _crashed_chat(tmp_path, monkeypatch, chats=('42',), send=None):
    """A Telegram chat (or several) whose first message was running when the owner died, a second queued
    behind it: ``(runner, booted authority, {chat: (lost, follower)}, sent)``."""
    from types import SimpleNamespace
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_ingress_context import native_callback, register_transport_home
    from hermes_constants import get_hermes_home
    from tests.gateway.test_command_bypass_active_session import _StubAdapter

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', '42')
    monkeypatch.setattr('gateway.run._hermes_home', tmp_path)
    runner = GatewayRunner(GatewayConfig(multiplex_profiles=False, sessions_dir=tmp_path / 'sessions'))
    adapter = _StubAdapter(PlatformConfig(enabled=True, token='fixture', typing_indicator=False), Platform.TELEGRAM)
    sent = []

    async def record(chat_id, content, **kwargs):
        if send is not None:
            await send(chat_id, content)
        sent.append((str(chat_id), content))
        return SendResult(success=True, message_id=str(len(sent)))
    monkeypatch.setattr(adapter, 'send', record)
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._wire_adapter_handlers(adapter)
    register_transport_home(runner, None, tmp_path)
    dead = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='dead')
    dead._schedule = lambda ref: None
    try:
        rows = {}
        for chat in chats:
            source = adapter.build_source(chat_id=chat, chat_type='dm', user_id='42')
            admitted = []
            for text in (f'book the flight {chat}', f'and a hotel {chat}'):
                event = MessageEvent(text=text, source=source, message_id=text)
                with native_callback(runner, event, get_hermes_home()):
                    admitted.append(await dead.admit_native(event))
            # Running when the process died.
            lost = dead.persistence.admissions.claim(epoch=dead.epoch, session_id=admitted[0].ref.session_id)
            rows[chat] = SimpleNamespace(lost=lost, follower=admitted[1], source=source)
        booted = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='booted')
        yield runner, booted, rows, sent
    finally:
        runner.session_store.close_all_db_handles()


async def _notices_sent(authority):
    await asyncio.gather(*list(getattr(authority, 'lost_turn_notices', ())))


@pytest.mark.asyncio
async def test_a_crash_lost_chat_turn_settles_at_boot_tells_the_chat_once_and_its_queue_runs(tmp_path, monkeypatch):
    """Two recovery passes racing over the same lost turn (#164405): one transition, one notice."""
    from gateway.run_runtime import recover_profile_native_sessions
    async with _crashed_chat(tmp_path, monkeypatch) as (runner, booted, rows, sent):
        chat = rows['42']
        scheduled = []
        booted._schedule = scheduled.append
        outcomes = await asyncio.gather(recover_profile_native_sessions(runner, booted),
                                        recover_profile_native_sessions(runner, booted))
        await _notices_sent(booted)
        row = booted.persistence.admissions.get(admission_id=chat.lost.admission_id)
        assert (row.status, row.outcome) == ('terminal', 'interrupted')
        notices = [text for _, text in sent if STOPPED in text]
        assert len(notices) == 1 and 'not be run again' in notices[0] and 'partly run' in notices[0], sent
        follower = booted.persistence.admissions.get(admission_id=chat.follower.admission_id)
        sid = chat.lost.target_session_id
        assert follower.status == 'queued' and {o[sid] for o in outcomes} == {'ready'}
        assert {r.session_id for r in scheduled} == {sid}


@pytest.mark.asyncio
async def test_a_lost_turn_whose_reply_is_durable_settles_completed_without_a_stopped_notice(tmp_path, monkeypatch):
    """The final reply was saved before the crash (and the crash-left reply recovery delivers it): the
    turn finished, so the chat is never told it stopped and invited to resend it (#166028)."""
    from gateway.run_runtime import recover_profile_native_sessions
    from tests.fixtures.storage_seed import seed_messages
    async with _crashed_chat(tmp_path, monkeypatch) as (runner, booted, rows, sent):
        chat = rows['42']
        sid = chat.lost.target_session_id
        seed_messages(booted.persistence, sid, {'role': 'user', 'content': 'book the flight 42'},
                      {'role': 'assistant', 'content': 'Flight booked.'})
        booted._schedule = lambda ref: None
        await recover_profile_native_sessions(runner, booted)
        await _notices_sent(booted)
        row = booted.persistence.admissions.get(admission_id=chat.lost.admission_id)
        assert (row.status, row.outcome) == ('terminal', 'completed')
        assert not [text for _, text in sent if STOPPED in text], sent
        assert [m.content for m in booted.persistence.messages.read_transcript(sid)][-1] == 'Flight booked.'


@pytest.mark.asyncio
async def test_a_message_redelivered_before_recovery_gets_one_notice_and_no_pause(tmp_path, monkeypatch):
    """Telegram redelivers the lost message to the new owner before startup recovery: it must not be
    told the chat is paused (send /discard) and then that it is not (#166028)."""
    from gateway.platforms.event import MessageEvent
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_ingress import admit_message
    from gateway.session_ingress_context import native_callback
    from hermes_constants import get_hermes_home
    async with _crashed_chat(tmp_path, monkeypatch) as (runner, booted, rows, sent):
        chat = rows['42']
        booted._schedule = lambda ref: None
        again = MessageEvent(text='book the flight 42', source=chat.source, message_id='book the flight 42')
        with native_callback(runner, again, get_hermes_home()):
            reply = await admit_message(booted, again)
        await recover_profile_native_sessions(runner, booted)
        await _notices_sent(booted)
        assert reply is None or '/discard' not in reply, reply
        texts = [text for _, text in sent] + ([reply] if reply else [])
        assert not [t for t in texts if 'paused' in t and '/discard' in t], texts
        assert len([t for t in texts if STOPPED in t]) == 1, texts
        row = booted.persistence.admissions.get(admission_id=chat.lost.admission_id)
        assert (row.status, row.outcome) == ('terminal', 'interrupted')


@pytest.mark.asyncio
async def test_a_stalled_notice_send_does_not_hold_another_chat_s_recovery(tmp_path, monkeypatch):
    """A slow adapter send for one chat's notice must not keep the next chat's queue unscheduled."""
    from gateway.run_runtime import recover_profile_native_sessions
    release = asyncio.Event()

    async def stall(chat_id, content):
        if STOPPED in content and str(chat_id) == '42':
            await release.wait()
    async with _crashed_chat(tmp_path, monkeypatch, chats=('42', '43'), send=stall) as (runner, booted, rows, sent):
        scheduled = []
        booted._schedule = scheduled.append
        await asyncio.wait_for(recover_profile_native_sessions(runner, booted), 10)
        assert {r.session_id for r in scheduled} == {rows[c].lost.target_session_id for c in ('42', '43')}
        release.set()
        await _notices_sent(booted)
        assert sorted(chat for chat, text in sent if STOPPED in text) == ['42', '43'], sent
