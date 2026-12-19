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


def _accept(booted, chat, captured):
    """The gateway's acceptance point (``commit_and_publish``): the result's settled outcome, and a
    ``completed`` one records the turn's completion. Then the process dies before the settle."""
    from gateway.session_results import prepare_result
    try:  # 7f56781c and before: the canonical uid was inferred from the result's tail row
        from agent.conversation_loop import _export_final_message_uid
    except ImportError:  # now: only finalization's selection sets it (_select below)
        def _export_final_message_uid(_):
            return None
    row = {'admission_id': chat.lost.admission_id, 'generation': chat.lost.generation,
           'target_session_id': chat.lost.target_session_id, 'payload': {'text': 'book the flight 42'}}
    value = captured['result']
    if 'final_message_uid' not in value:
        _export_final_message_uid(value)
    present = captured.pop('present', None)
    if present is not None:
        value['final_response'] = present(value['final_response'])  # presentation after the uid is fixed
    outcome, _ = prepare_result(row, value.get('final_response') or '', 'completed', captured)
    try:
        from gateway.turn_completion import record_accepted_completion
    except ImportError:  # before the gateway recorded completion
        return
    import inspect
    if 'response' in inspect.signature(record_accepted_completion).parameters:  # def471d3's text lookup
        record_accepted_completion(booted.persistence, row, outcome, captured, value.get('final_response') or '')
    else:
        record_accepted_completion(booted.persistence, row, outcome, captured)


def _finalizing_agent(persistence, sid):
    """A flushing agent with what ``finalize_turn`` and the codex runtime read, stubbed to no-ops."""
    from types import SimpleNamespace
    from agent.turn_finalizer import _SESSION_COST_KEYS, _SESSION_TOKEN_KEYS
    agent = _flushing_agent(persistence, sid)
    agent.model, agent.provider, agent.base_url = 'gpt-5', 'openai-codex', 'http://127.0.0.1:1'
    agent._skill_nudge_interval, agent.valid_tool_names, agent._iters_since_skill = 0, [], 0
    for key in (*_SESSION_TOKEN_KEYS, *_SESSION_COST_KEYS):
        setattr(agent, 'session_' + key, 0)
    for name in ('_drain_pending_steer', 'clear_interrupt', '_drop_trailing_empty_response_scaffolding',
                 '_save_trajectory', '_cleanup_task_resources', '_emit_diagnostic_status'):
        setattr(agent, name, lambda *a, **k: None)
    agent._sync_external_memory_for_turn = lambda **k: None
    agent._tool_guardrail_halt_decision = None
    agent.context_compressor = SimpleNamespace(last_prompt_tokens=0)
    return agent


def _select(agent, messages, final, recovered=False):
    """Finalization's reply selection (the tail close): the selected row's uid as a value, or None."""
    from agent.turn_finalizer import _close_transcript_tail
    uid = _close_transcript_tail(agent, messages, final, False, recovered)
    return {'final_message_uid': uid} if isinstance(uid, str) else {}


def _turn_copied(runner, booted, chat, monkeypatch):
    """A compaction's copy of an earlier answer lands past the claim; the turn never produced a result."""
    from persistence.conversation.messages import NewMessage
    booted.persistence.messages.append_batch(chat.lost.target_session_id, [
        NewMessage(role='user', content='book the flight 42'), NewMessage(role='assistant', content='Flight booked.')])


def _turn_interrupted(runner, booted, chat, monkeypatch):
    """A streamed fragment the agent cut short; its result is interrupted."""
    agent = _flushing_agent(booted.persistence, chat.lost.target_session_id)
    messages = [{'role': 'user', 'content': 'book the flight 42'},
                {'role': 'assistant', 'content': 'Flight boo', 'finish_reason': 'interrupted',
                 'display_metadata': {'interrupted': True}}]
    agent._flush_messages_to_session_db(messages, [])
    _accept(booted, chat, {'result': {'final_response': 'Flight boo', 'interrupted': True, 'messages': messages}})


def _turn_interim(runner, booted, chat, monkeypatch):
    """verify-on-stop sends the draft back for checks: an interim answer, the turn goes on (no result)."""
    import os
    from agent.turn_stop_gates import apply_stop_gates
    agent = _flushing_agent(booted.persistence, chat.lost.target_session_id)
    agent._turn_file_mutation_paths = {os.path.abspath('agent/session_persistence.py')}
    monkeypatch.setenv('HERMES_VERIFY_ON_STOP', '1')
    verdict = apply_stop_gates(agent, {'role': 'assistant', 'content': 'Draft before checks'},
                               final_response='Draft before checks',
                               messages=[{'role': 'user', 'content': 'book the flight 42'}], conversation_history=[],
                               pending_verification_response=None, pending_verification_response_previewed=False)
    assert verdict.continue_turn


def _turn_text(runner, booted, chat, monkeypatch):
    """An ordinary final answer the agent flushed, accepted by the gateway."""
    agent = _flushing_agent(booted.persistence, chat.lost.target_session_id)
    messages = [{'role': 'user', 'content': 'book the flight 42'}, {'role': 'assistant', 'content': 'Flight booked.'}]
    agent._flush_messages_to_session_db(messages, [])
    _accept(booted, chat, {'result': {'final_response': 'Flight booked.', 'completed': True, 'messages': messages,
                                      **_select(agent, messages, 'Flight booked.')}})


def _turn_microcompact(runner, booted, chat, monkeypatch):
    """A stream-recovered final that end-of-turn micro-compaction syncs to the transcript first."""
    from agent.context_compressor import ContextCompressor
    from agent.turn_finalizer import _close_transcript_tail, _recover_final_from_stream
    sid = chat.lost.target_session_id
    agent = _flushing_agent(booted.persistence, sid)
    earlier = [{'role': 'user', 'content': 'earlier user'}, {'role': 'assistant', 'content': 'earlier answer'}]
    agent._flush_messages_to_session_db(earlier, [])
    messages = earlier + [{'role': 'user', 'content': 'book the flight 42'}]
    agent._current_streamed_assistant_text = 'Flight booked.'
    agent._flush_messages_to_session_db(messages, [])
    final, recovered = _recover_final_from_stream(agent, None, False, False)
    selected = _select(agent, messages, final, recovered)
    compressor = object.__new__(ContextCompressor)
    compressor._session_db = compressor._persistence = booted.persistence
    compressor._session_id, compressor._micro_compact_rolling_summary = sid, 'old exchange'
    held = list(messages)
    _, watermark = compressor._micro_start_watermark(held)
    messages = compressor._splice_micro_compact_result(held, *compressor._find_one_exchange(held, 0, len(held)))
    compressor._sync_micro_compact_to_db(messages, held=held, start_watermark=watermark)
    agent._persist_session(messages, [])
    _accept(booted, chat, {'result': {'final_response': final, 'completed': True, 'messages': messages, **selected}})


def _turn_codex(runner, booted, chat, monkeypatch):
    """A native codex_app_server turn: it never runs finalize_turn; its projected reply is the answer."""
    from types import SimpleNamespace
    from agent.codex_runtime import run_codex_app_server_turn
    from agent.conversation_loop import _turn_without_loop
    from agent.transports.codex_app_server_session import TurnResult
    agent = _finalizing_agent(booted.persistence, chat.lost.target_session_id)
    messages = [{'role': 'user', 'content': 'book the flight 42'}]
    agent._flush_messages_to_session_db(messages, [])
    agent.session_api_calls, agent.api_mode = 0, 'codex_app_server'

    class Transport:
        def ensure_started(self):
            return 'thread'

        def run_turn(self, **_):
            return TurnResult(final_text='Flight booked.', projected_messages=[
                {'role': 'assistant', 'content': 'Flight booked.'}], thread_id='thread', turn_id='t')
    agent._codex_session = Transport()
    agent._run_codex_app_server_turn = lambda **kwargs: run_codex_app_server_turn(agent, **kwargs)
    state = SimpleNamespace(messages=messages, user_message='book the flight 42', original_user_message='book the flight 42',
                            _spoken_reply_note='', effective_task_id='t', _should_review_memory=False, turn_id='1')
    result = _turn_without_loop(agent, state, '')
    assert result['completed'] and result['final_response'] == 'Flight booked.'
    _accept(booted, chat, {'result': result, 'usage': {}})


def _turn_summary(runner, booted, chat, monkeypatch):
    """The model's summary accepted when the iteration budget runs out: the agent reports
    completed=False, the gateway settles the delivered summary completed."""
    from types import SimpleNamespace
    from agent.chat_completion_helpers import handle_max_iterations
    from agent.turn_finalizer import finalize_turn
    agent = _finalizing_agent(booted.persistence, chat.lost.target_session_id)
    messages = [{'role': 'user', 'content': 'book the flight 42'}]
    agent._flush_messages_to_session_db(messages, [])
    agent.max_iterations = 1
    agent.iteration_budget = SimpleNamespace(remaining=0, used=1, max_total=1)
    agent._handle_max_iterations = lambda m, n: handle_max_iterations(agent, m, n)
    agent.quiet_mode = agent.suppress_status_output = True
    agent.api_mode, agent._cached_system_prompt, agent.ephemeral_system_prompt = 'codex_responses', '', None
    agent.prefill_messages, agent._image_rejecting_models = [], set()
    agent._should_sanitize_tool_calls = lambda *a: False
    agent._copy_reasoning_content_for_api = lambda *a: None
    agent._sanitize_api_messages = agent._drop_thinking_only_and_merge_users = lambda m: m
    agent._build_api_kwargs = lambda msgs: {'input': msgs}
    agent._interruptible_api_call = lambda kwargs: SimpleNamespace(content='Flight booked.', tool_calls=[])
    agent._get_transport = lambda: SimpleNamespace(normalize_response=lambda response: response)
    result = finalize_turn(agent, final_response=None, api_call_count=1, interrupted=False, failed=False,
                           messages=messages, conversation_history=[], effective_task_id='t', turn_id='1',
                           user_message='book the flight 42', original_user_message='book the flight 42',
                           _should_review_memory=False, _turn_exit_reason='budget_exhausted')
    assert result['final_response'] == 'Flight booked.' and not result['completed']
    _accept(booted, chat, {'result': result, 'usage': {}})


async def _turn_fallback(runner, booted, chat, monkeypatch):
    """An agent without a writable handle whose final was recovered from the stream (its completed
    flag is False): the gateway's transcript writer persists it, the gateway settles it completed."""
    from types import SimpleNamespace
    from gateway.platforms.event import MessageEvent
    messages = [{'role': 'user', 'content': 'book the flight 42'}, {'role': 'assistant', 'content': 'Flight booked.'}]
    # The agent (no writable handle) finalized: its selection is the value the fallback writer carries.
    result = {'agent_persisted': False, 'completed': False, 'final_response': 'Flight booked.', 'messages': messages,
              **_select(SimpleNamespace(), messages, 'Flight booked.')}
    prepared = SimpleNamespace(history=[], persist_user_message=None, message_text='book the flight 42',
                               persist_user_timestamp=None, persist_user_display_kind=None, persistence_owner=None)
    await runner._hmwa_persist_turn_transcript(
        event=MessageEvent(text='book the flight 42', source=chat.source, message_id='a'), source=chat.source,
        session_entry=runner.session_store.get_or_create_session(chat.source),
        session_key=runner._session_key_for_source(chat.source), agent_result=result, agent_messages=messages,
        prepared=prepared, response='Flight booked.', agent_failed_early=False,
        hidden_reasoning_incomplete=False, is_context_overflow_failure=False)
    _accept(booted, chat, {'result': result, 'usage': {}})


def _turn_exact(runner, booted, chat, monkeypatch):
    """A verification draft with the final's exact text is durable, a tool call follows, and the final's
    own insert fails (held for retry). Only the final's uid may prove completion: none is durable."""
    import sqlite3
    agent = _flushing_agent(booted.persistence, chat.lost.target_session_id)
    messages = [{'role': 'user', 'content': 'book the flight 42'}, {'role': 'assistant', 'content': 'Flight booked.'}]
    agent._flush_messages_to_session_db(messages, [])  # the draft a stop gate sent back for checks
    call = {'id': 'c1', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{}'}}
    messages += [{'role': 'assistant', 'content': '', 'tool_calls': [call]},
                 {'role': 'tool', 'tool_call_id': 'c1', 'content': 'ok'}]
    agent._flush_messages_to_session_db(messages, [])
    real = booted.persistence

    class FailingInsert:  # the final's insert alone is rejected (a full disk), the store otherwise intact
        def __getattr__(self, name):
            return getattr(real, name)

        class messages:
            @staticmethod
            def append_batch(*args, **kwargs):
                raise sqlite3.OperationalError('database or disk is full')
    agent.persistence = agent._session_db = FailingInsert()
    messages.append({'role': 'assistant', 'content': 'Flight booked.'})
    selected = _select(agent, messages, 'Flight booked.')  # finalization selects it, then its write fails
    try:
        agent._flush_messages_to_session_db(messages, [])
    except sqlite3.DatabaseError:  # the writer's failure, held for retry
        pass
    agent.persistence = agent._session_db = real
    _accept(booted, chat, {'result': {'final_response': 'Flight booked.', 'completed': True, 'messages': messages,
                                      **selected}})


def _turn_media(runner, booted, chat, monkeypatch):
    """The final is durable (after an identical earlier draft); delivery then appends an auto-media
    suffix to the reply text. The completion names the final's own row by uid, never by text."""
    agent = _flushing_agent(booted.persistence, chat.lost.target_session_id)
    messages = [{'role': 'user', 'content': 'book the flight 42'}, {'role': 'assistant', 'content': 'Flight booked.'},
                {'role': 'user', 'content': '[verify before finishing]'},
                {'role': 'assistant', 'content': 'Flight booked.'}]
    agent._flush_messages_to_session_db(messages, [])
    _accept(booted, chat, {'result': {'final_response': 'Flight booked.', 'completed': True, 'messages': messages,
                                      **_select(agent, messages, 'Flight booked.')},
                           'present': lambda text: text + '\nMEDIA:/a.png'})


def _turn_empty(runner, booted, chat, monkeypatch):
    """A verify-on-stop draft is durable, then every retry comes back empty (empty_response_exhausted):
    finalization selects no reply row, so the draft is never this turn's answer."""
    from types import SimpleNamespace
    from agent.turn_finalizer import finalize_turn
    agent = _finalizing_agent(booted.persistence, chat.lost.target_session_id)
    messages = [{'role': 'user', 'content': 'book the flight 42'},
                {'role': 'assistant', 'content': 'Draft: all tests passed.'}]  # the gate's nudge is scaffolding
    agent._flush_messages_to_session_db(messages, [])
    agent.max_iterations = 10
    agent.iteration_budget = SimpleNamespace(remaining=5, used=5, max_total=10)
    agent.quiet_mode = agent.suppress_status_output = True
    result = finalize_turn(agent, final_response=None, api_call_count=5, interrupted=False, failed=False,
                           messages=messages, conversation_history=[], effective_task_id='t', turn_id='1',
                           user_message='book the flight 42', original_user_message='book the flight 42',
                           _should_review_memory=False, _turn_exit_reason='empty_response_exhausted')
    assert not result.get('final_message_uid'), result
    _accept(booted, chat, {'result': result, 'usage': {}})


def _turn_prev(runner, booted, chat, monkeypatch):
    """A history-only early return (no model call this turn) whose messages end on the PREVIOUS turn's
    durable reply: selection only happens inside the current turn, so it names nothing."""
    agent = _flushing_agent(booted.persistence, chat.lost.target_session_id)
    history = [{'role': 'user', 'content': 'previous question'}, {'role': 'assistant', 'content': 'Previous reply.'}]
    agent._flush_messages_to_session_db(history, [])
    _accept(booted, chat, {'result': {'final_response': None, 'completed': False, 'failed': False,
                                      'messages': list(history)}, 'usage': {}})


_TURNS = {'copied': _turn_copied, 'interrupted': _turn_interrupted, 'interim': _turn_interim, 'text': _turn_text,
          'microcompact': _turn_microcompact, 'codex': _turn_codex, 'summary': _turn_summary,
          'fallback': _turn_fallback, 'exact': _turn_exact, 'media': _turn_media,
          'empty': _turn_empty, 'prev': _turn_prev}
_COMPLETED = ('text', 'microcompact', 'codex', 'summary', 'fallback', 'media')


@pytest.mark.asyncio
@pytest.mark.parametrize('shape', list(_TURNS))
async def test_a_lost_turn_is_completed_only_by_its_own_completion_record(tmp_path, monkeypatch, shape):
    """A turn is completed only by its own record, written at the gateway's acceptance point: where
    the native settle path turns the producer's result into a ``completed`` outcome, just before the
    settle commits, and only for a durable reply. Here the process dies right after that point.
    Every producer funnels through it: an ordinary answer (``text``), a stream-recovered final
    micro-compaction wrote first (``microcompact``), the native ``codex`` app-server turn, the
    ``summary`` accepted at budget exhaustion, the gateway's ``fallback`` writer with a stale
    completed flag. Each settles ``completed`` with no stopped notice and is delivered once.
    ``copied`` (a compaction's copy, no result), ``interrupted`` (a cut-off fragment) and ``interim``
    (a draft a verify-on-stop gate sent back) never reach a completed outcome: settled
    ``interrupted``, one "may have partly run" notice, never delivered (#166028)."""
    from gateway.run_runtime import recover_profile_native_sessions
    async with _crashed_chat(tmp_path, monkeypatch) as (runner, booted, rows, sent):
        chat = rows['42']
        sid = chat.lost.target_session_id
        pending = _TURNS[shape](runner, booted, chat, monkeypatch)
        if pending is not None:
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
        if shape in _COMPLETED:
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
