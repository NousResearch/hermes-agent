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


def _flushing_agent(persistence, sid):
    """A real ``SessionPersistenceMixin`` writer on *sid* (the agent's flush and save paths)."""
    from agent.session_persistence import SessionPersistenceMixin

    class Agent(SessionPersistenceMixin):
        def _emit_interim_assistant_message(self, msg):
            pass

        def _interim_content_was_streamed(self, content):
            return True
    agent = Agent()
    agent.persistence = agent._session_db = persistence
    agent._session_db_created, agent.session_id = True, sid
    agent._flushed_db_message_ids, agent._last_flushed_db_idx = set(), 0
    return agent


def _write_turn(shape, runner, booted, chat, monkeypatch):
    """Persist the lost turn's rows the way *shape* names, under its claimed execution."""
    import os
    from contextlib import nullcontext
    from persistence.conversation.messages import NewMessage
    sid = chat.lost.target_session_id
    try:
        from agent.turn_completion_scope import claimed_turn
    except ImportError:  # before the completion record existed
        def claimed_turn(*_):
            return nullcontext()
    user = NewMessage(role='user', content='book the flight 42')
    if shape in ('copied', 'interrupted'):
        reply = NewMessage(role='assistant', content='Flight booked.') if shape == 'copied' else NewMessage(
            role='assistant', content='Flight boo', finish_reason='interrupted', display_metadata={'interrupted': True})
        booted.persistence.messages.append_batch(sid, [user])
        with claimed_turn(chat.lost.admission_id, chat.lost.generation):
            if shape == 'copied':
                booted.persistence.messages.append_batch(sid, [reply])  # a compaction's copy: no recorder ran
            else:
                agent = _flushing_agent(booted.persistence, sid)
                agent._flush_messages_to_session_db([{'role': 'user', 'content': 'book the flight 42'},
                                                     {'role': 'assistant', 'content': 'Flight boo',
                                                      'finish_reason': 'interrupted',
                                                      'display_metadata': {'interrupted': True}}], [])
        return
    agent = _flushing_agent(booted.persistence, sid)
    messages = [{'role': 'user', 'content': 'book the flight 42'}]
    with claimed_turn(chat.lost.admission_id, chat.lost.generation):
        if shape == 'interim':
            # verify-on-stop sends the draft back for checks: an interim answer, the turn goes on.
            from agent.turn_stop_gates import apply_stop_gates
            agent._turn_file_mutation_paths = {os.path.abspath('agent/session_persistence.py')}
            monkeypatch.setenv('HERMES_VERIFY_ON_STOP', '1')
            verdict = apply_stop_gates(agent, {'role': 'assistant', 'content': 'Draft before checks'},
                                       final_response='Draft before checks', messages=messages,
                                       conversation_history=[], pending_verification_response=None,
                                       pending_verification_response_previewed=False)
            assert verdict.continue_turn
        elif shape == 'recorded':
            # The finalizer, once every gate returned finish: the recorder flushes the final, then records.
            messages.append({'role': 'assistant', 'content': 'Flight booked.'})
            try:
                from agent.turn_completion_scope import record_accepted_final
            except ImportError:
                agent._flush_messages_to_session_db(messages, [])
            else:
                assert record_accepted_final(agent, messages, [])
        elif shape == 'microcompact':
            # A stream-recovered final, then end-of-turn micro-compaction syncs the transcript first.
            from agent.context_compressor import ContextCompressor
            from agent.turn_finalizer import _close_transcript_tail, _recover_final_from_stream
            earlier = [{'role': 'user', 'content': 'earlier user'}, {'role': 'assistant', 'content': 'earlier answer'}]
            agent._flush_messages_to_session_db(earlier, [])
            messages = earlier + messages
            agent._current_streamed_assistant_text = 'Flight booked.'
            agent._flush_messages_to_session_db(messages, [])
            final, recovered = _recover_final_from_stream(agent, None, False, False)
            _close_transcript_tail(agent, messages, final, False, recovered)
            try:
                from agent.turn_completion_scope import record_accepted_final
            except ImportError:
                pass
            else:
                record_accepted_final(agent, messages, [])  # the finalizer's step before micro-compaction
            compressor = object.__new__(ContextCompressor)
            compressor._session_db = compressor._persistence = booted.persistence
            compressor._session_id, compressor._micro_compact_rolling_summary = sid, 'old exchange'
            held = list(messages)
            _, watermark = compressor._micro_start_watermark(held)
            messages = compressor._splice_micro_compact_result(held, *compressor._find_one_exchange(held, 0, len(held)))
            compressor._sync_micro_compact_to_db(messages, held=held, start_watermark=watermark)
            agent._persist_session(messages, [])
        elif shape == 'fallback':
            # An agent without a writable handle: the gateway's transcript writer persists the answer.
            from types import SimpleNamespace
            from gateway.platforms.event import MessageEvent
            key = runner._session_key_for_source(chat.source)
            prepared = SimpleNamespace(history=[], persist_user_message=None, message_text='book the flight 42',
                                       persist_user_timestamp=None, persist_user_display_kind=None,
                                       persistence_owner=None)
            return runner._hmwa_persist_turn_transcript(
                event=MessageEvent(text='book the flight 42', source=chat.source, message_id='a'), source=chat.source,
                session_entry=runner.session_store.get_or_create_session(chat.source), session_key=key,
                agent_result={'agent_persisted': False, 'completed': True, 'final_response': 'Flight booked.'},
                agent_messages=[{'role': 'user', 'content': 'book the flight 42'},
                                {'role': 'assistant', 'content': 'Flight booked.'}],
                prepared=prepared, response='Flight booked.', agent_failed_early=False,
                hidden_reasoning_incomplete=False, is_context_overflow_failure=False)


@pytest.mark.asyncio
@pytest.mark.parametrize('shape', ['recorded', 'microcompact', 'fallback', 'copied', 'interrupted', 'interim'])
async def test_a_lost_turn_is_completed_only_by_its_own_completion_record(tmp_path, monkeypatch, shape):
    """A turn is completed only by its own record, written by the one recorder once its final answer is
    accepted (every stop/continuation gate returned finish) and only for a durable reply.
    ``recorded``: the finalizer's recorder; ``microcompact``: a stream-recovered final that end-of-turn
    micro-compaction would otherwise write first; ``fallback``: the gateway's transcript writer for an
    agent without a writable handle. Each settles ``completed`` with no stopped notice, and its reply
    is delivered once. ``copied`` (a compaction's copy of an earlier answer), ``interrupted`` (a cut-off
    streamed fragment) and ``interim`` (a draft a verify-on-stop gate sent back for checks) are no
    completion: settled ``interrupted``, one "may have partly run" notice, never delivered (#166028)."""
    from gateway.run_runtime import recover_profile_native_sessions
    async with _crashed_chat(tmp_path, monkeypatch) as (runner, booted, rows, sent):
        chat = rows['42']
        sid = chat.lost.target_session_id
        pending = _write_turn(shape, runner, booted, chat, monkeypatch)
        if pending is not None:
            from contextlib import nullcontext
            try:
                from agent.turn_completion_scope import claimed_turn
            except ImportError:
                def claimed_turn(*_):
                    return nullcontext()
            with claimed_turn(chat.lost.admission_id, chat.lost.generation):
                await pending
        booted._schedule = lambda ref: None
        await recover_profile_native_sessions(runner, booted)
        await _notices_sent(booted)
        row = booted.persistence.admissions.get(admission_id=chat.lost.admission_id)
        notices = [text for _, text in sent if STOPPED in text]
        history = runner.session_store.load_transcript(sid)
        try:
            from gateway.crash_left_completion import reply_completed_its_turn as proven
        except ImportError:  # before the completion record existed: the reply's shape decided
            def proven(*_):
                return True
        delivered = proven(runner.session_store, sid, history) and runner._crash_left_reply(
            history, 0, chat.source) is not None
        if shape in ('recorded', 'microcompact', 'fallback'):
            assert (row.status, row.outcome) == ('terminal', 'completed') and not notices, sent
            assert delivered and [m for m in history if m.get('content') == 'Flight booked.'], history
        else:
            assert (row.status, row.outcome) == ('terminal', 'interrupted') and len(notices) == 1, sent
            assert not delivered


@pytest.mark.asyncio
@pytest.mark.parametrize('race', [False, True])
async def test_a_message_redelivered_before_recovery_gets_one_notice_and_no_pause(tmp_path, monkeypatch, race):
    """Telegram redelivers the lost message to the new owner before startup recovery: it must not be
    told the chat is paused (send /discard) and then that it is not (#166028). ``race``: a concurrent
    drain settles the turn between this message's read and its pause; the exact admission and
    generation are re-read first, so no pause goes out."""
    from gateway import session_unattended_unknown
    from gateway.platforms.event import MessageEvent
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_ingress import admit_message
    from gateway.session_ingress_context import native_callback
    from hermes_constants import get_hermes_home
    async with _crashed_chat(tmp_path, monkeypatch) as (runner, booted, rows, sent):
        chat = rows['42']
        booted._schedule = lambda ref: None
        if race:
            settle = session_unattended_unknown.settle_unattended_unknown

            async def lost_the_race(authority, ref):
                await settle(authority, ref)  # the concurrent drain wins and tells the chat
                return False                  # this caller saw no unknown row left to settle
            monkeypatch.setattr(session_unattended_unknown, 'settle_unattended_unknown', lost_the_race)
        again = MessageEvent(text='book the flight 42', source=chat.source, message_id='book the flight 42')
        with native_callback(runner, again, get_hermes_home()):
            reply = await admit_message(booted, again)
        await recover_profile_native_sessions(runner, booted)
        await _notices_sent(booted)
        assert reply is None, reply
        texts = [text for _, text in sent]
        assert not [t for t in texts if '/discard' in t], texts
        assert len([t for t in texts if STOPPED in t]) == 1, texts
        row = booted.persistence.admissions.get(admission_id=chat.lost.admission_id)
        assert (row.status, row.outcome) == ('terminal', 'interrupted')


@pytest.mark.asyncio
@pytest.mark.parametrize('ending', ['released', 'shutdown'])
async def test_a_stalled_notice_send_does_not_hold_another_chat_s_recovery(tmp_path, monkeypatch, caplog, ending):
    """A slow adapter send for one chat's notice must not keep the next chat's queue unscheduled.
    ``shutdown``: the owner retires while it is still stalled; the sends get a bounded grace period
    before the adapters go, the stalled one is cancelled and logged, the other was delivered."""
    from gateway import session_unattended_unknown
    from gateway.run_runtime import _retire_profile_authority, recover_profile_native_sessions
    release = asyncio.Event()
    drain = getattr(session_unattended_unknown, 'drain_lost_turn_notices', None)  # absent before the grace
    if ending == 'shutdown' and drain is not None:
        monkeypatch.setattr(drain, '__defaults__', (0.3,))

    async def stall(chat_id, content):
        if STOPPED in content and str(chat_id) == '42':
            await release.wait()
    async with _crashed_chat(tmp_path, monkeypatch, chats=('42', '43'), send=stall) as (runner, booted, rows, sent):
        scheduled = []
        booted._schedule = scheduled.append
        await asyncio.wait_for(recover_profile_native_sessions(runner, booted), 10)
        assert {r.session_id for r in scheduled} == {rows[c].lost.target_session_id for c in ('42', '43')}
        if ending == 'released':
            release.set()
            await _notices_sent(booted)
            assert sorted(chat for chat, text in sent if STOPPED in text) == ['42', '43'], sent
            return
        assert await _retire_profile_authority(booted, timeout=5)
        assert not [t for t in booted.lost_turn_notices if not t.done()]
        assert [chat for chat, text in sent if STOPPED in text] == ['43'], sent
        assert 'cancelled at shutdown' in caplog.text and rows['42'].lost.admission_id in caplog.text
