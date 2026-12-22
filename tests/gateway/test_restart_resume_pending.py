"""Tests for the resume_pending session continuity path.

Covers the behaviour introduced to fix the ``Gateway shutting down ...
task will be interrupted`` follow-up bug (spec: PR #11852, builds on
PRs #9850, #9934, #7536):

1. When a gateway restart drain times out and agents are force-interrupted,
   the affected sessions are flagged ``resume_pending=True`` — not
   ``suspended`` — so the next user message on the same session_key
   auto-resumes from the existing transcript instead of being converted
   into a fresh session.

2. ``suspended=True`` (from ``/stop`` or stuck-loop escalation) still
   wins over ``resume_pending`` — the forced-wipe path is preserved.

3. The restart-resume system note injected into the next user message is
   a superset of the existing tool-tail auto-continue note (from
   PR #9934), using session-entry metadata rather than just transcript
   shape so it fires even when the interrupted transcript does NOT end
   with a ``tool`` role.

4. The existing ``.restart_failure_counts`` stuck-loop counter from
   PR #7536 remains the single source of escalation — no parallel
   counter is added on ``SessionEntry``.
"""

import asyncio
import logging
import os
import time
from datetime import datetime, timedelta, timezone, UTC
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from session_rules.recovery import DANGLING_NOTICES
from gateway.config import GatewayConfig, HomeChannel, Platform
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import (
    _AGENT_PENDING_SENTINEL,
    _auto_continue_freshness_window,
    _coerce_gateway_timestamp,
    _is_fresh_gateway_interruption,
    _last_transcript_timestamp,
    _prepare_resume_pending_message,
    _should_clear_resume_pending_after_turn,
    build_resume_recovery_note,
)
from gateway.session import SessionEntry, SessionSource, SessionStore
from tests.gateway.restart_test_helpers import (
    RestartTestAdapter,
    make_restart_runner,
    make_restart_source,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_resume_pending_is_cleared_only_after_successful_turn():
    """Interrupted/failed drain results must keep the restart recovery marker.

    Regression for dogfood failure: during gateway restart the interrupted run
    returned an empty final response and was normalized into a user-facing
    fallback, but the gateway cleared ``resume_pending`` before startup could
    auto-resume it.
    """
    assert _should_clear_resume_pending_after_turn({"final_response": "done"}) is True
    assert _should_clear_resume_pending_after_turn({"completed": True}) is True
    assert _should_clear_resume_pending_after_turn({"interrupted": True}) is False
    assert _should_clear_resume_pending_after_turn({"completed": False}) is False
    assert _should_clear_resume_pending_after_turn({"failed": True}) is False
    assert _should_clear_resume_pending_after_turn({"partial": True}) is False
    assert _should_clear_resume_pending_after_turn({"error": "boom"}) is False


def _make_source(platform=Platform.TELEGRAM, chat_id="123", user_id="u1"):
    return SessionSource(platform=platform, chat_id=chat_id, user_id=user_id)


def _make_store(tmp_path):
    return SessionStore(sessions_dir=tmp_path, config=GatewayConfig())


def _call(name, call_id):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": '{"to": "bob"}'}}


def _tool_row(*calls, **fields):
    return {"role": "assistant", "content": "", "tool_calls": list(calls), **fields}


def _result_row(call_id):
    return {"role": "tool", "tool_call_id": call_id, "content": "done"}


def _build_agent_history(history: list) -> list:
    """Mirror gateway/run.py's ``history → agent_history`` conversion.

    This is the transformation that strips ``timestamp`` off tool/tool_call
    rows before the agent sees them.  Tests that check the freshness gate
    must go through this conversion so they exercise the *real* data the
    note-injection code sees.
    """
    agent_history: list = []
    for msg in history:
        role = msg.get("role")
        if not role or role in {"session_meta", "system"}:
            continue
        has_tool_calls = "tool_calls" in msg
        has_tool_call_id = "tool_call_id" in msg
        is_tool_message = role == "tool"
        if has_tool_calls or has_tool_call_id or is_tool_message:
            agent_history.append({k: v for k, v in msg.items() if k != "timestamp"})
        else:
            content = msg.get("content")
            if content:
                agent_history.append({"role": role, "content": content})
    return agent_history


def _simulate_note_injection(
    history: list,
    user_message: str,
    resume_entry: SessionEntry | None,
    *,
    agent_history: list | None = None,
    window_secs: float | None = None,
) -> str:
    """Mirror the note-injection logic in gateway/run.py _run_agent().

    The freshness signal reads ``history[-1].timestamp`` (the raw transcript
    row), NOT ``agent_history[-1].timestamp`` (which has been stripped).
    Tests pass the raw ``history`` — ``agent_history`` is derived from it
    via the real conversion if not supplied explicitly.
    """
    if agent_history is None:
        agent_history = _build_agent_history(history)

    window = (
        float(window_secs)
        if window_secs is not None
        else _auto_continue_freshness_window()
    )
    interruption_is_fresh = _is_fresh_gateway_interruption(
        _last_transcript_timestamp(history),
        window_secs=window,
    )

    message = user_message
    resume_mark_is_fresh = False
    if resume_entry is not None and getattr(resume_entry, "resume_pending", False):
        resume_mark_is_fresh = _is_fresh_gateway_interruption(
            getattr(resume_entry, "last_resume_marked_at", None),
            window_secs=window,
        )
    is_resume_pending = bool(
        resume_entry is not None
        and getattr(resume_entry, "resume_pending", False)
        and (interruption_is_fresh or resume_mark_is_fresh)
    )
    has_fresh_tool_tail = bool(
        agent_history
        and agent_history[-1].get("role") == "tool"
        and interruption_is_fresh
    )

    if is_resume_pending:
        reason = getattr(resume_entry, "resume_reason", None) or "restart_timeout"
        # Real production note builder — extracted to module scope in
        # gateway/run.py so tests exercise the actual strings.
        message = build_resume_recovery_note(reason, message)
    elif has_fresh_tool_tail:
        message = (
            "[System note: A new message has arrived. The conversation "
            "history contains pending tool outputs from an interrupted turn. "
            "IGNORE those pending results. Address the user's NEW message "
            "below FIRST. Do NOT re-execute old tool calls from the history.]\n\n"
            + message
        )

    # Empty-turn safety net: mirrors gateway/run.py — a blank
    # auto-resume turn on a resume_pending session must never reach the model.
    if (
        isinstance(message, str)
        and not message.strip()
        and resume_entry is not None
        and getattr(resume_entry, "resume_pending", False)
    ):
        sn_reason = getattr(resume_entry, "resume_reason", None) or "restart_timeout"
        message = build_resume_recovery_note(sn_reason, "")
    return message


# ---------------------------------------------------------------------------
# SessionEntry field + serialization
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# SessionStore.mark_resume_pending / clear_resume_pending
# ---------------------------------------------------------------------------


class TestMarkResumePending:
    def test_marks_existing_session(self, tmp_path):
        store = _make_store(tmp_path)
        source = _make_source()
        entry = store.get_or_create_session(source)

        assert store.mark_resume_pending(entry.session_key) is True
        refreshed = store._entries[entry.session_key]
        assert refreshed.resume_pending is True
        assert refreshed.resume_reason == "restart_timeout"
        assert refreshed.last_resume_marked_at is not None



class TestClearResumePending:

    def test_returns_false_when_not_pending(self, tmp_path):
        store = _make_store(tmp_path)
        source = _make_source()
        entry = store.get_or_create_session(source)
        # Not marked
        assert store.clear_resume_pending(entry.session_key) is False


# ---------------------------------------------------------------------------
# SessionStore.get_or_create_session resume_pending behaviour
# ---------------------------------------------------------------------------


class TestGetOrCreateResumePending:

    def test_resume_pending_follows_compression_tip(self, tmp_path):
        """Interrupted platform mappings must not stay pinned to compressed roots."""
        store = _make_store(tmp_path)
        source = _make_source(
            platform=Platform.DISCORD,
            chat_id="wx-chat",
            user_id="wx-user",
        )
        first = store.get_or_create_session(source)
        original_sid = first.session_id
        store.mark_resume_pending(first.session_key)

        with patch.object(
            store, "_compression_tip_for_session_id", return_value="child-session"
        ) as mock_tip:
            second = store.get_or_create_session(source)

        assert second.session_id == "child-session"
        assert second.resume_pending is True
        mock_tip.assert_called_with(original_sid)


# ---------------------------------------------------------------------------
# Restart-resume system-note injection
# ---------------------------------------------------------------------------


class TestResumePendingSystemNote:
    def _pending_entry(self, reason="restart_timeout") -> SessionEntry:
        now = datetime.now()
        return SessionEntry(
            session_key="agent:main:telegram:dm:1",
            session_id="sid",
            created_at=now,
            updated_at=now,
            resume_pending=True,
            resume_reason=reason,
            last_resume_marked_at=now,
        )

    def test_empty_message_noninteractive_note_continues_task(self):
        """Non-interactive platforms (webhook, API server): nobody can answer
        'what next?', so the resumed turn must complete the interrupted work
        instead of acknowledging (#57056)."""
        note = build_resume_recovery_note("restart_timeout", "", interactive=False)
        assert note != build_resume_recovery_note("restart_timeout", "", interactive=True)
        assert "CONTINUE the interrupted task" in note
        assert "ask what they would like to do next" not in note
        # Must not tell the model to skip the unfinished work it should finish.
        assert "skip any unfinished work" not in note
        # But still guards against re-running already-recorded tool calls.
        assert "already appear in the history" in note

    @pytest.mark.parametrize("interactive", [True, False])
    def test_empty_message_note_continues_task_and_guards_unknown_effects(self, interactive):
        """Startup auto-resume continues the unanswered task on every platform (a chat user no
        longer gets "restored — what next?"), and a tool call with no recorded result is treated as
        an unknown effect to inspect, not something to blindly redo."""
        note = build_resume_recovery_note("restart_timeout", "", interactive=interactive)
        assert "CONTINUE the interrupted task" in note
        assert "ask what they would like to do next" not in note
        assert "skip any unfinished work" not in note
        assert "first step that has no recorded result" in note
        assert "UNKNOWN effect" in note
        assert "inspect current state before retrying" in note

    def test_real_new_message_comes_first_and_can_resume_the_task(self):
        """After a restart the user is told "send any message and I'll resume": their "continue"
        must not arrive wrapped in "skip any unfinished work", while an unrelated message still wins."""
        note = build_resume_recovery_note("restart_timeout", "continue", interactive=True)
        assert "NEW message below comes first" in note
        assert "If it asks to continue" in note
        assert "follow the new message instead" in note
        assert "skip any unfinished work" not in note
        assert "UNKNOWN effect" in note
        assert note.endswith("\n\ncontinue")

    def test_unanswered_tool_call_survives_sequence_repair_in_the_model_facing_history(self):
        """Sequence repair drops a tool call with no recorded result before the model sees the
        history, so the resume note itself must carry the call's name, arguments and id."""
        from session_rules.turns import repair_message_sequence
        history = [
            {"role": "user", "content": "buy one unit of SKU-7"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_order_1", "type": "function",
             "function": {"name": "submit_order", "arguments": '{"sku": "SKU-7", "qty": 1}'}}]},
        ]
        note, _ = _prepare_resume_pending_message("restart_timeout", "", interactive=True, history=history)
        model_facing = [*history, {"role": "user", "content": note}]
        repair_message_sequence(None, model_facing)
        assert not any(m.get("tool_calls") for m in model_facing)  # the structured call is gone...
        seen = "\n".join(str(m.get("content")) for m in model_facing)
        # ...but the model still sees what may have run.
        assert "submit_order" in seen and '"sku": "SKU-7"' in seen and "call_order_1" in seen
        assert "outcome UNKNOWN" in seen

    def test_id_reused_by_an_unanswered_later_round_is_still_named(self):
        """A result for an id in round 1 of a turn does not answer a later call that reuses the id (providers
        with constant ids); host-fed histories reach the note unrepaired and un-uniquified."""
        def call(name):
            return {"id": "call_0", "type": "function", "function": {"name": name, "arguments": "{}"}}
        history = [
            {"role": "user", "content": "read the file, then tell Bob"},
            {"role": "assistant", "content": "", "tool_calls": [call("read_file")]},
            {"role": "tool", "tool_call_id": "call_0", "content": "data"},
            {"role": "assistant", "content": "", "tool_calls": [call("send_message")]},
        ]
        note, _ = _prepare_resume_pending_message("restart_timeout", "", interactive=True, history=history)
        assert "- send_message {} (call id call_0)" in note
        assert note.count("(call id ") == 1

    @pytest.mark.parametrize(('turn', 'named'), [
        pytest.param([_tool_row(_call('send_message', 'call_0'), _call('list_dir', 'call_1')), _result_row('call_1'),
                      _tool_row(_call('read_file', 'call_0')), _result_row('call_0')],
                     'send_message', id='earlier-round-unanswered-later-round-answered'),
        pytest.param([_tool_row(_call('send_message', 'call_0')), _tool_row(_call('read_file', 'call_0')),
                      _result_row('call_0')],
                     'send_message', id='consecutive-rows-one-result'),
        pytest.param([_tool_row(_call('interim_x', 'call_0'), codex_reasoning_items=[
                          {'id': 'rs_1', 'type': 'reasoning', 'encrypted_content': 'x'}]),
                      _tool_row(_call('send_message', 'call_0')), _result_row('call_0')],
                     'interim_x', id='codex-interim-before-answered-call'),
    ])
    def test_answer_to_a_reused_id_never_covers_another_rounds_unanswered_call(self, turn, named):
        """One result answers one call: an answered later call that reuses an earlier unanswered call's id must
        not hide the earlier call, nor get named in its place."""
        history = [{"role": "user", "content": "tell Bob, then read the file"}, *turn]
        note, _ = _prepare_resume_pending_message("restart_timeout", "", interactive=True, history=history)
        assert f'- {named} {{"to": "bob"}} (call id call_0)' in note
        assert note.count("(call id ") == 1

    @pytest.mark.parametrize(('search_result', 'named'), [
        pytest.param('partial\n[Command interrupted]', ['read_file', 'search_files'], id='interrupted-read-only-batch'),
        pytest.param('hits', [], id='successful-batch'),
    ])
    def test_interrupted_read_only_batch_dropped_from_replay_is_named(self, search_result, named):
        """Sequence repair merges consecutive call rows; the request copy then drops the whole read-only block
        with an interrupted result, so the model sees neither read answered and the note must name both."""
        history = [
            {"role": "user", "content": "look around"},
            _tool_row(_call('read_file', 'call_read')), _tool_row(_call('search_files', 'call_search')),
            _result_row('call_read'), {"role": "tool", "tool_call_id": "call_search", "content": search_result},
        ]
        note = build_resume_recovery_note("restart_timeout", "", history=history, shown=history)
        assert [n for n in ('read_file', 'search_files') if f'- {n} ' in note] == named
        assert note.count("(call id ") == len(named)

    def test_interrupted_side_effecting_block_keeps_its_orphan_notice_unnamed(self):
        """A side-effecting interrupted block stays in the replay with an UNKNOWN-effect notice of its own."""
        history = [
            {"role": "user", "content": "restart it"}, _tool_row(_call('terminal', 'call_term')),
            {"role": "tool", "tool_call_id": "call_term", "content": "[Command interrupted]"},
        ]
        note = build_resume_recovery_note("restart_timeout", "", history=history, shown=history)
        assert "(call id " not in note

    # answers = stored results (read first, then write); named = calls the note must list;
    # shown = tool results the model-facing history keeps.
    @pytest.mark.parametrize(('case', 'answers', 'text', 'named', 'shown'), [
        pytest.param('plain', 0, '', {'call_read', 'call_write'}, [DANGLING_NOTICES[0]], id='no-result'),
        pytest.param('started', 0, '', {'call_read', 'call_write'}, [DANGLING_NOTICES[0]], id='read-dispatch-recorded'),
        # The replay's projected warning for the write is not its result, so the recorded dispatch stays named.
        pytest.param('started_write', 1, '', {'call_write'}, ['read data', DANGLING_NOTICES[0]],
                     id='write-dispatch-recorded-read-result-only'),
        pytest.param('started_write', 2, '', set(), ['read data', 'saved'], id='write-dispatch-recorded-both-results'),
        pytest.param('plain', 1, '', {'call_write'}, ['read data', DANGLING_NOTICES[0]], id='read-result-only'),
        pytest.param('plain', 1, 'continue', {'call_write'}, ['read data', DANGLING_NOTICES[0]], id='read-result-only-user-text'),
        pytest.param('plain', 2, '', set(), ['read data', 'saved'], id='both-results'),
        pytest.param('cached', 1, '', set(), ['read data', 'saved'], id='newer-live-history-has-write'),
        pytest.param('cached_dangling', 0, '', {'call_write'}, ['read data', DANGLING_NOTICES[0]],
                     id='newer-live-history-ends-in-unanswered-write'),
        pytest.param('merged', 1, '', {'call_write'}, ['read data', DANGLING_NOTICES[0]], id='merged-request'),
        pytest.param('observed', 1, '', {'call_write'}, ['read data', DANGLING_NOTICES[0]], id='observed-chatter-after-results'),
        pytest.param('addressed', 1, '', set(), ['read data', DANGLING_NOTICES[0]], id='later-addressed-message'),
        # A mismatched fresh read falls back to the snapshot, which now retains the unanswered
        # write. Name that action, never the newer turn's call_late (late_addressed below).
        pytest.param('mismatched', 1, '', {'call_write'}, ['read data', DANGLING_NOTICES[0]], id='last-user-mismatch'),
        pytest.param('read_failure', 1, '', set(), ['read data', DANGLING_NOTICES[0]], id='evidence-read-fails'),
        pytest.param('split_calls', 2, '', set(), ['read data', 'saved'], id='one-call-per-assistant-row'),
        pytest.param('chatter_between', 2, '', {'call_write'}, ['read data', DANGLING_NOTICES[0]], id='observed-chatter-between-results'),
        pytest.param('reused_id', 0, '', {'call_write'}, ['read data', DANGLING_NOTICES[0]], id='reused-id-second-round-unanswered'),
        pytest.param('late_chatter', 1, '', {'call_write'}, ['read data', DANGLING_NOTICES[0]], id='observed-chatter-after-initial-load'),
        pytest.param('late_addressed', 1, '', {'call_write'}, ['read data', DANGLING_NOTICES[0]], id='newer-addressed-call-then-chatter-after-load'),
    ])
    def test_reopened_transcript_names_only_missing_results(self, tmp_path, caplog, case, answers, text, named, shown):
        from gateway.run_turn_runner import TurnRunner
        from gateway.turn_context import TurnContext

        source = _make_source()
        store = _make_store(tmp_path)
        entry = store.get_or_create_session(source)
        sid = entry.session_id
        if case == 'merged':
            store.append_to_transcript(sid, {'role': 'user', 'content': 'first instruction'})
        store.append_to_transcript(sid, {'role': 'user', 'content': 'read then write'})
        calls = [
            {'id': 'call_read', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{}'}},
            {'id': 'fc_item', 'call_id': 'call_write', 'type': 'function',
             'function': {'name': 'write_file', 'arguments': '{"path":"target.txt"}'}},
        ]
        if case == 'reused_id':
            # An answered first round reads under the id the unanswered write reuses.
            store.append_to_transcript(sid, {'role': 'assistant', 'content': '', 'tool_calls': [
                dict(calls[1], function={'name': 'read_file', 'arguments': '{}'})]})
            store.append_to_transcript(sid, {'role': 'tool', 'tool_call_id': 'call_write', 'content': 'read data'})
            calls = calls[1:]
        for row_calls in {'split_calls': [calls[:1], calls[1:]], 'cached_dangling': []}.get(case, [calls]):
            store.append_to_transcript(sid, {'role': 'assistant', 'content': '', 'tool_calls': row_calls})
        started = {'started': 'call_read', 'started_write': 'call_write'}.get(case)
        if started:
            owner = store._persistence_for_session_id(sid)
            request = store.load_transcript(sid, repair_alternation=False)[-1]
            assert owner.coordination.try_acquire_turn_lease(session_id=sid, holder='turn', ttl_seconds=300.0)
            assert owner.messages.record_tool_attempt(
                sid, message_uid=request['message_uid'], call_id=started, call_uid=request['_tool_call_uids'][started],
                attempt_uid='first', turn_lease_holder='turn',
            )
            owner.coordination.release_turn_lease(session_id=sid, holder='turn')
        results = [('call_read', 'read data'), ('call_write', 'saved')][:answers]
        for n, (call_id, result) in enumerate(results):
            if case == 'chatter_between' and n:
                store.append_to_transcript(sid, {'role': 'user', 'content': 'side chatter', 'observed': True})
            store.append_to_transcript(sid, {'role': 'tool', 'tool_call_id': call_id, 'content': result})
        if case in ('observed', 'addressed'):
            store.append_to_transcript(sid, {'role': 'user', 'content': 'later message', 'observed': case == 'observed'})
        assert store.mark_resume_pending(entry.session_key)
        store.close_all_db_handles()

        runner, _ = make_restart_runner()
        runner.session_store = reopened = _make_store(tmp_path)
        try:
            assert reopened.get_or_create_session(source).session_id == sid
            ctx = TurnContext(source=source, session_id=sid, session_key=entry.session_key, message=text,
                              history=reopened.load_transcript(sid), user_config={},
                              channel_prompt='observed Telegram group context' if case in (
                                  'observed', 'addressed', 'chatter_between', 'late_chatter', 'late_addressed') else None)
            if case == 'mismatched':
                ctx.history[0]['message_uid'] = 'different-user'
            turn = TurnRunner(runner, ctx)
            cached = case in ('cached', 'cached_dangling')
            agent = None
            if cached:
                live = reopened.load_transcript(sid, repair_alternation=False)
                if case == 'cached':
                    live.append({'role': 'tool', 'tool_call_id': 'call_write', 'content': 'saved'})
                else:
                    # The store never got this round; the replay pairs the trailing write with an
                    # orphan-recovery result, which is not a result of its own.
                    live += [{'role': 'assistant', 'content': '', 'tool_calls': calls[:1]},
                             {'role': 'tool', 'tool_call_id': 'call_read', 'content': 'read data'},
                             {'role': 'assistant', 'content': '', 'tool_calls': calls[1:]}]
                agent = MagicMock(session_id=sid, _session_messages=live)
            history, _, _ = turn._load_turn_history(agent, cached)
            # Rows the Telegram observer (or a newer addressed request) appends between the load and the note.
            if case == 'late_addressed':
                reopened.append_to_transcript(sid, {'role': 'user', 'content': 'now search'})
                reopened.append_to_transcript(sid, {'role': 'assistant', 'content': '', 'tool_calls': [
                    {'id': 'call_late', 'type': 'function', 'function': {'name': 'search_files', 'arguments': '{}'}}]})
            if case in ('late_chatter', 'late_addressed'):
                reopened.append_to_transcript(sid, {'role': 'user', 'content': 'side chatter', 'observed': True})
            if case == 'read_failure':
                from gateway.session_transcript import TranscriptReadError
                with caplog.at_level(logging.WARNING, logger='gateway.run_resume_evidence'), \
                        patch.object(reopened, 'load_transcript', side_effect=TranscriptReadError(sid)) as read:
                    persist, _ = turn._prepare_turn_message(history)
                read.assert_called_once_with(sid, repair_alternation=False)
                assert any(r.levelno == logging.WARNING and sid in r.getMessage() for r in caplog.records)
            else:
                persist, _ = turn._prepare_turn_message(history)
            assert ctx.message is not None and 'UNKNOWN effect' in ctx.message
            for call_id in ('call_read', 'call_write'):
                assert (f'call id {call_id})' in ctx.message) == (call_id in named)
            assert ('write_file' in ctx.message and 'target.txt' in ctx.message) == ('call_write' in named)
            assert ctx.message.count('(call id ') == len(named)
            for call_id in ('call_read', 'call_write'):
                marked = f'call id {call_id}) — dispatch recorded' in ctx.message
                assert marked == (call_id == started and call_id in named)
            assert ('outcome UNKNOWN' in ctx.message) == bool(named)
            assert ('could not be read back' in ctx.message) == (case == 'read_failure')
            assert [m['content'] for m in history if m['role'] == 'tool'] == shown
            assert persist == (text or ctx.message)
        finally:
            reopened.close_all_db_handles()

    def test_unreadable_dispatch_evidence_still_names_the_call_and_is_logged(self, caplog):
        """Evidence that could not be read leaves the call named as UNKNOWN, unmarked, and says so in the log."""
        from types import SimpleNamespace
        from gateway.run_resume_evidence import resume_evidence_history, unanswered_tool_calls_record

        user = {'role': 'user', 'content': 'read it', 'message_uid': 'u1'}
        request = {'role': 'assistant', 'content': '', 'message_uid': 'a1', '_tool_call_uids': {'call_read': 'cu1'},
                   'tool_calls': [{'id': 'call_read', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{}'}}]}
        store = MagicMock()
        store.load_transcript.return_value = [user, request]
        store.tool_attempt_counts.side_effect = OSError('disk I/O error')
        ctx = SimpleNamespace(history=[user], session_id='s1')
        with caplog.at_level(logging.WARNING, logger='gateway.run_resume_evidence'):
            found = resume_evidence_history(store, SimpleNamespace(session_id='s1'), ctx, [user], separate_observed=False)
        record = unanswered_tool_calls_record(found, [user])
        assert 'call id call_read)' in record and 'dispatch recorded' not in record
        assert any('dispatch evidence' in r.getMessage() for r in caplog.records)

    def test_folded_list_tool_call_uids_preserve_dispatch_recorded_marker(self):
        """Folded assistant rows map a repeated provider call id to a list of occurrence uids;
        unanswered_tool_calls_record must resolve each occurrence via ordered_tool_call_uids."""
        from gateway.run_resume_evidence import ResumeEvidence, unanswered_tool_calls_record

        user = {'role': 'user', 'content': 'run both', 'message_uid': 'u1'}
        request = {
            'role': 'assistant', 'content': '', 'message_uid': 'a1',
            '_tool_call_uids': {'call_0': ['cu1', 'cu2']},
            'tool_calls': [
                {'id': 'call_0', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{"path":"a"}'}},
                {'id': 'call_0', 'type': 'function', 'function': {'name': 'write_file', 'arguments': '{"path":"b"}'}},
            ],
        }
        record = unanswered_tool_calls_record(ResumeEvidence([user, request], dispatched=frozenset({'cu2'})), [user])
        lines = [line for line in record.splitlines() if line.startswith('- ')]
        assert len(lines) == 2
        assert 'read_file' in lines[0] and 'dispatch recorded' not in lines[0]
        assert 'write_file' in lines[1] and 'dispatch recorded; may have run, completion unconfirmed' in lines[1]

    def test_dispatch_evidence_with_no_store_to_read_is_a_read_failure(self, tmp_path):
        """No persistence behind the session must read as "could not read" (the note's WARNING path), never as
        "nothing was recorded"."""
        from gateway.session_transcript import TranscriptReadError
        store = _make_store(tmp_path)
        with patch.object(store, '_persistence_for_session_id', return_value=None), pytest.raises(TranscriptReadError):
            store.tool_attempt_counts('s1', 'a1')

    def test_webhook_event_never_selects_ask_the_user(self):
        """A non-interactive adapter's event carries text too; nobody is there to answer."""
        from gateway.platforms.webhook import WebhookAdapter
        note = build_resume_recovery_note(
            "restart_timeout", "event: order.created", interactive=WebhookAdapter.interactive_resume)
        assert "ask the user" not in note
        assert "report that step as unverified" in note



    def test_resume_note_is_persisted_instead_of_original_empty_message(self):
        """The auto-resume note must not leave an empty row in state.db."""
        message, persisted = _prepare_resume_pending_message(
            "restart_timeout", "", interactive=False
        )

        assert message
        assert persisted == message
        assert persisted != ""

    def test_whitespace_only_message_also_persists_the_note(self):
        """A whitespace-only startup event is as blank as an empty one —
        persisting it verbatim would recreate the sanitizer loop (#86580)."""
        message, persisted = _prepare_resume_pending_message(
            "shutdown_timeout", "   ", interactive=True
        )

        assert persisted == message
        assert persisted.strip()

    def test_real_user_text_persists_clean_not_the_scaffolded_note(self):
        """When the user typed real text while resume was pending, the durable
        transcript keeps their clean words; only the MODEL sees the wrapped
        recovery note (transcript stays scaffold-free)."""
        message, persisted = _prepare_resume_pending_message(
            "restart_timeout", "what were we doing?", interactive=True
        )

        assert persisted == "what were we doing?"
        assert "[System note:" not in persisted
        assert message != persisted
        assert "what were we doing?" in message
        assert "[System note:" in message


    def test_resume_pending_fires_without_tool_tail(self):
        """Key improvement over PR #9934: the restart-resume note fires
        even when the transcript's last role is NOT ``tool``."""
        entry = self._pending_entry()
        history = [
            {"role": "user", "content": "run a long thing", "timestamp": time.time() - 10},
            {"role": "assistant", "content": "ok, starting...", "timestamp": time.time()},
        ]
        result = _simulate_note_injection(history, "ping", resume_entry=entry)
        assert "[System note:" in result
        assert "gateway restart" in result


    def test_no_resume_pending_preserves_tool_tail_note(self):
        """Regression: the old PR #9934 tool-tail behaviour is unchanged."""
        history = [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "function": {"name": "x", "arguments": "{}"}},
            ], "timestamp": time.time() - 1},
            {"role": "tool", "tool_call_id": "c1", "content": "result",
             "timestamp": time.time()},
        ]
        result = _simulate_note_injection(history, "ping", resume_entry=None)
        assert "[System note:" in result
        assert "pending tool outputs" in result

    def test_stale_resume_pending_does_not_inject_restart_note(self):
        """Old restart markers must not revive an unrelated stale task.

        The transcript's last row is from an hour ago — well outside the
        default 1h freshness window (fixture uses window=1800 to exercise
        the stale path without tying the test to the production default).
        """
        entry = self._pending_entry()
        entry.last_resume_marked_at = datetime.now() - timedelta(hours=1)

        history = [
            {"role": "assistant", "content": "old in progress",
             "timestamp": time.time() - 3600},
        ]
        result = _simulate_note_injection(
            history=history,
            user_message="start a new task",
            resume_entry=entry,
            window_secs=1800,
        )
        assert result == "start a new task"


    def test_stale_tool_tail_does_not_inject_auto_continue_note(self):
        """The core bug fix: stale tool-tail must not revive a dead task.

        Uses window_secs=1800 (30 min) to verify the gate fires at 1h —
        keeps the test stable regardless of the production default.
        """
        history = [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "function": {"name": "x", "arguments": "{}"}},
            ], "timestamp": time.time() - 3601},
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": "stale result",
                "timestamp": time.time() - 3600,
            },
        ]
        result = _simulate_note_injection(
            history,
            "start a new task",
            resume_entry=None,
            window_secs=1800,
        )
        assert result == "start a new task"

    def test_stale_tool_tail_with_production_data_shape(self):
        """Regression guard for #16802: exercise the REAL production path
        where ``agent_history`` has been stripped of timestamps.

        The original PR #16802 fix read ``agent_history[-1].get("timestamp")``
        — which is always ``None`` at runtime because the gateway strips
        ``timestamp`` off tool/tool_call rows in ``history → agent_history``.
        This test builds a stale history, runs it through the real
        ``_build_agent_history`` conversion, then asserts:

          1. The stripped ``agent_history`` carries NO timestamp (protects
             against someone "fixing" the original PR by re-adding the
             stripped field — which would break the API contract).
          2. The freshness gate still correctly classifies the transcript
             as stale because the signal is read from ``history`` BEFORE
             the strip.
          3. No auto-continue note is injected.
        """
        history = [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "function": {"name": "x", "arguments": "{}"}},
            ], "timestamp": time.time() - 7201},
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": "stale result",
                "timestamp": time.time() - 7200,  # 2 hours old
            },
        ]
        agent_history = _build_agent_history(history)

        # Invariant 1: strip contract preserved
        assert agent_history[-1]["role"] == "tool"
        assert "timestamp" not in agent_history[-1], (
            "agent_history tool rows must NOT carry a timestamp — the "
            "freshness gate must read from raw history, not agent_history"
        )

        # Invariant 2+3: stale classification, no note injection
        result = _simulate_note_injection(
            history,
            "start a new task",
            resume_entry=None,
            agent_history=agent_history,
        )
        assert result == "start a new task"

    def test_freshness_gate_disabled_via_zero_window(self):
        """window_secs=0 restores pre-fix behaviour (always inject)."""
        history = [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "function": {"name": "x", "arguments": "{}"}},
            ], "timestamp": time.time() - 86400},
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": "day-old result",
                "timestamp": time.time() - 86400,  # 24 hours old
            },
        ]
        result = _simulate_note_injection(
            history, "ping", resume_entry=None, window_secs=0,
        )
        assert "[System note:" in result
        assert "pending tool outputs" in result

    def test_legacy_history_without_timestamps_still_injects(self):
        """Transcripts predating timestamp persistence must keep the old
        behaviour — freshness unknown → treat as fresh."""
        history = [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "function": {"name": "x", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "result"},
        ]
        result = _simulate_note_injection(history, "ping", resume_entry=None)
        assert "[System note:" in result
        assert "pending tool outputs" in result


# ---------------------------------------------------------------------------
# Freshness helpers
# ---------------------------------------------------------------------------


class TestFreshnessHelpers:


    def test_coerce_iso_string(self):
        iso = "2026-04-18T12:00:00+00:00"
        expected = datetime.fromisoformat(iso).timestamp()
        assert _coerce_gateway_timestamp(iso) == pytest.approx(expected, abs=1e-3)


    def test_coerce_rejects_garbage(self):
        assert _coerce_gateway_timestamp(None) is None
        assert _coerce_gateway_timestamp("") is None
        assert _coerce_gateway_timestamp("not-a-timestamp") is None
        assert _coerce_gateway_timestamp(True) is None  # bool rejected
        assert _coerce_gateway_timestamp(False) is None
        assert _coerce_gateway_timestamp([1, 2, 3]) is None


    def test_is_fresh_window_bounds(self):
        now = 1_700_000_000.0
        # 1h window, 30min old → fresh
        assert _is_fresh_gateway_interruption(
            now - 1800, now=now, window_secs=3600,
        ) is True
        # 1h window, 2h old → stale
        assert _is_fresh_gateway_interruption(
            now - 7200, now=now, window_secs=3600,
        ) is False
        # 1h window, exactly at boundary → fresh (<=)
        assert _is_fresh_gateway_interruption(
            now - 3600, now=now, window_secs=3600,
        ) is True


    def test_last_transcript_timestamp_skips_meta(self):
        history = [
            {"role": "user", "content": "hi", "timestamp": 100.0},
            {"role": "assistant", "content": "hey", "timestamp": 200.0},
            {"role": "session_meta", "content": "tools:{}", "timestamp": 999.0},
            {"role": "system", "content": "ignore", "timestamp": 999.0},
        ]
        assert _last_transcript_timestamp(history) == 200.0


    def test_auto_continue_freshness_window_reads_env(self, monkeypatch):
        monkeypatch.setenv("HERMES_AUTO_CONTINUE_FRESHNESS", "7200")
        assert _auto_continue_freshness_window() == 7200.0



# ---------------------------------------------------------------------------
# Drain-timeout path marks sessions resume_pending
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_drain_timeout_marks_resume_pending():
    """End-to-end: a drain timeout during gateway stop should flag every
    active session as resume_pending BEFORE the interrupt fires, so the
    next startup auto-resumes them."""
    runner, adapter = make_restart_runner()
    adapter.disconnect = AsyncMock()
    runner._restart_drain_timeout = 0.05

    running_agent = MagicMock()
    session_key_one = "agent:main:telegram:dm:A"
    session_key_two = "agent:main:telegram:dm:B"
    runner._running_agents = {
        session_key_one: running_agent,
        session_key_two: MagicMock(),
    }

    # Plug a mock session_store that records marks.
    session_store = MagicMock()
    session_store.mark_resume_pending = MagicMock(return_value=True)
    runner.session_store = session_store

    with patch("gateway.status.remove_pid_file"), patch(
        "gateway.status.publish_runtime_status"
    ):
        await runner.stop()

    # Both active sessions were marked with the shutdown_timeout reason.
    calls = session_store.mark_resume_pending.call_args_list
    marked = {args[0][0] for args in calls}
    assert marked == {session_key_one, session_key_two}
    for args in calls:
        assert args[0][1] == "shutdown_timeout"


# ---------------------------------------------------------------------------
# Gateway startup auto-resume
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_startup_auto_resume_skips_unauthorized_owner():
    """A resume-pending session whose owner is no longer authorized under the
    current allowlist must not receive a synthesized agent turn on restart.

    Auto-resume dispatches a full agent turn without going through the normal
    inbound-message auth gate, so it re-checks _is_user_authorized here
    (issue #23778).  An unauthorized owner is skipped WITHOUT claiming a
    _running_agents slot or persisting one — the slot claim happens only
    after this gate passes.
    """
    runner, adapter = make_restart_runner()
    runner._is_user_authorized = lambda _source: False
    runner._persist_active_agents = MagicMock()
    source = make_restart_source(chat_id="revoked-chat")
    pending_entry = SessionEntry(
        session_key="agent:main:telegram:dm:revoked-chat",
        session_id="sid",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        origin=source,
        platform=Platform.TELEGRAM,
        chat_type="dm",
        resume_pending=True,
        resume_reason="restart_timeout",
        last_resume_marked_at=datetime.now(),
    )
    runner.session_store._entries = {pending_entry.session_key: pending_entry}
    adapter.handle_message = AsyncMock()

    scheduled = runner._schedule_resume_pending_sessions()
    await asyncio.sleep(0)

    assert scheduled == 0
    adapter.handle_message.assert_not_called()
    # No slot was claimed and nothing was persisted for the skipped session.
    assert pending_entry.session_key not in runner._running_agents
    runner._persist_active_agents.assert_not_called()


@pytest.mark.asyncio
async def test_reconnect_reschedule_is_platform_scoped():
    """The platform filter limits the pass to that platform's sessions, so
    reconnecting one platform never resumes another's pending session."""
    runner, adapter = make_restart_runner()
    tg_source = make_restart_source(chat_id="tg-chat")
    discord_source = SessionSource(
        platform=Platform.DISCORD, chat_id="dc-chat", chat_type="dm", user_id="u1"
    )
    tg_entry = SessionEntry(
        session_key="agent:main:telegram:dm:tg-chat",
        session_id="sid-tg",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        origin=tg_source,
        platform=Platform.TELEGRAM,
        chat_type="dm",
        resume_pending=True,
        resume_reason="restart_interrupted",
        last_resume_marked_at=datetime.now(),
    )
    discord_entry = SessionEntry(
        session_key="agent:main:discord:dm:dc-chat",
        session_id="sid-dc",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        origin=discord_source,
        platform=Platform.DISCORD,
        chat_type="dm",
        resume_pending=True,
        resume_reason="restart_interrupted",
        last_resume_marked_at=datetime.now(),
    )
    runner.session_store._entries = {
        tg_entry.session_key: tg_entry,
        discord_entry.session_key: discord_entry,
    }
    adapter.handle_message = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: adapter}

    scheduled = runner._schedule_resume_pending_sessions(platform=Platform.TELEGRAM)
    await asyncio.sleep(0)

    # Only the telegram session is resumed; the discord session waits for its
    # own reconnect.
    assert scheduled == 1
    adapter.handle_message.assert_awaited_once()
    event = adapter.handle_message.await_args.args[0]
    assert event.source == tg_source


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(time, "tzset"), reason="needs a POSIX process timezone switch")
@pytest.mark.parametrize("aware_marker", [False, True], ids=["naive-local", "aware-utc"])
async def test_startup_auto_resume_freshness_survives_spring_forward(monkeypatch, aware_marker):
    """A session marked 20 minutes before boot is inside a 60-minute window even when a DST
    spring-forward falls between the two (naive wall-clock subtraction read it as 80 minutes)."""
    runner, adapter = make_restart_runner()
    source = make_restart_source(chat_id="dst-chat")
    monkeypatch.setenv("HERMES_AUTO_CONTINUE_FRESHNESS", "3600")
    original_tz = os.environ.get("TZ")
    try:
        os.environ["TZ"] = "America/New_York"
        time.tzset()
        # 2026-03-08: clocks jump 02:00 -> 03:00, so 01:50 -> 03:10 is 20 real minutes.
        marked = datetime(2026, 3, 8, 1, 50)
        now = datetime(2026, 3, 8, 3, 10)
        if aware_marker:
            marked = datetime.fromtimestamp(marked.timestamp(), tz=UTC)

        class _FrozenDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return now if tz is None else datetime.fromtimestamp(now.timestamp(), tz=tz)

        # Freeze both wall clocks the startup path could read.
        monkeypatch.setattr("gateway.run_startup.datetime", _FrozenDatetime, raising=False)
        monkeypatch.setattr(time, "time", lambda: now.timestamp())
        entry = SessionEntry(
            session_key="agent:main:telegram:dm:dst-chat",
            session_id="sid-dst",
            created_at=marked,
            updated_at=marked,
            origin=source,
            platform=Platform.TELEGRAM,
            chat_type="dm",
            resume_pending=True,
            resume_reason="restart_interrupted",
            last_resume_marked_at=marked,
        )
        runner.session_store._entries = {entry.session_key: entry}
        adapter.handle_message = AsyncMock()

        scheduled = runner._schedule_resume_pending_sessions()
    finally:
        if original_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = original_tz
        time.tzset()
    await asyncio.sleep(0)

    assert scheduled == 1
    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_served_profile_reconnect_resumes_what_boot_deferred():
    """A served profile's session whose own bot is offline at boot is deferred (never answered from the
    default bot) "for the reconnect watcher" -- which must then resume it through that profile's bot."""
    runner, primary = make_restart_runner()
    runner.config.multiplex_profiles = True
    runner._primary_profile_name = "default"
    runner._profile_adapters = {"coder": {}}
    runner._profile_failed_platforms = {}
    source = SessionSource(
        platform=Platform.TELEGRAM, chat_id="c1", chat_type="dm", user_id="u1", profile="coder"
    )
    entry = SessionEntry(
        session_key="agent:coder:telegram:dm:c1",
        session_id="sid-c",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        origin=source,
        platform=Platform.TELEGRAM,
        chat_type="dm",
        resume_pending=True,
        resume_reason="restart_interrupted",
        last_resume_marked_at=datetime.now(),
        transport_profile="coder",
    )
    runner.session_store._entries = {entry.session_key: entry}
    primary.handle_message = AsyncMock()
    assert runner._schedule_resume_pending_sessions() == 0  # boot: coder's bot is down

    coder = RestartTestAdapter()
    coder.handle_message = AsyncMock()
    runner._sync_voice_mode_state_to_adapter = MagicMock()
    runner._redeliver_failed_obligations_for_platform = AsyncMock(return_value=0)
    runner._secondary_reconnect_attempt = AsyncMock(return_value=(coder, True))
    await runner._run_secondary_profile_reconnect("coder", Platform.TELEGRAM)
    for _ in range(50):
        await asyncio.sleep(0)

    primary.handle_message.assert_not_called()
    coder.handle_message.assert_awaited_once()
    assert coder.handle_message.await_args.args[0].source.profile == "coder"


@pytest.mark.asyncio
async def test_startup_restore_waits_for_resume_before_draining_inbound():
    """Queued inbound turns replay only after startup resume tasks finish."""
    runner, adapter = make_restart_runner()
    runner._startup_restore_in_progress = True
    runner._startup_restore_queue = []
    runner._startup_restore_tasks = []

    source = make_restart_source(chat_id="restore-chat")
    pending_entry = SessionEntry(
        session_key="agent:main:telegram:dm:restore-chat",
        session_id="sid",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        origin=source,
        platform=Platform.TELEGRAM,
        chat_type="dm",
        resume_pending=True,
        resume_reason="restart_interrupted",
        last_resume_marked_at=datetime.now(),
    )
    runner.session_store._entries = {pending_entry.session_key: pending_entry}

    resume_done = asyncio.Event()
    seen: list[str] = []

    async def fake_handle_message(event: MessageEvent) -> None:
        if event.internal:
            seen.append("resume-start")
            task = asyncio.create_task(resume_done.wait())
            adapter._session_tasks[pending_entry.session_key] = task
            return
        seen.append(f"inbound:{event.text}")

    adapter.handle_message = fake_handle_message

    scheduled = runner._schedule_resume_pending_sessions()
    await asyncio.sleep(0)

    inbound = MessageEvent(
        text="hello",
        message_type=MessageType.TEXT,
        source=source,
    )
    assert await runner._handle_message(inbound) is None
    assert scheduled == 1
    assert seen == ["resume-start"]
    assert runner._startup_restore_queue == [inbound]

    finish_task = asyncio.create_task(runner._finish_startup_restore())
    await asyncio.sleep(0)
    assert seen == ["resume-start"]

    resume_done.set()
    await finish_task

    assert seen == ["resume-start", "inbound:hello"]
    assert runner._startup_restore_queue == []
    assert runner._startup_restore_in_progress is False


@pytest.mark.asyncio
async def test_one_raising_replay_neither_wedges_gate_nor_eats_queue(monkeypatch):
    """A replay whose adapter handle_message raises must not strand the inbound
    gate closed, must not abort the drain, and must not lose the remaining queue."""
    runner, adapter = make_restart_runner()
    runner._startup_restore_in_progress = True
    runner._startup_restore_queue = []
    runner._startup_restore_tasks = []
    monkeypatch.setenv("HERMES_STARTUP_WARMUP_TIMEOUT", "0")
    runner._start_startup_warmup()

    handled: list[str] = []

    async def fake_handle_message(event: MessageEvent) -> None:
        if event.source.chat_id == "bad-chat":
            raise RuntimeError("adapter exploded mid-drain")
        handled.append(event.text)

    adapter.handle_message = fake_handle_message

    bad_source = make_restart_source(chat_id="bad-chat")
    good_source = make_restart_source(chat_id="good-chat")
    runner._queue_startup_restore_event(
        MessageEvent(text="first", message_type=MessageType.TEXT, source=bad_source))
    runner._queue_startup_restore_event(
        MessageEvent(text="second", message_type=MessageType.TEXT, source=good_source))

    await asyncio.wait_for(runner._finish_startup_restore(), timeout=5)

    assert runner._startup_restore_in_progress is False
    assert handled == ["second"]
    assert runner._startup_restore_queue == []


@pytest.mark.asyncio
async def test_post_drain_inbound_processes_instead_of_queueing(monkeypatch):
    """After a contained replay failure the gate is open, so the next inbound
    event dispatches instead of queueing into the (drained) restore queue."""
    runner, adapter = make_restart_runner()
    runner._startup_restore_in_progress = True
    runner._startup_restore_queue = []
    runner._startup_restore_tasks = []
    monkeypatch.setenv("HERMES_STARTUP_WARMUP_TIMEOUT", "0")
    runner._start_startup_warmup()

    async def exploding_handle_message(event: MessageEvent) -> None:
        raise RuntimeError("boom")

    adapter.handle_message = exploding_handle_message
    runner._queue_startup_restore_event(
        MessageEvent(text="doomed", message_type=MessageType.TEXT,
                     source=make_restart_source(chat_id="bad-chat")))

    await asyncio.wait_for(runner._finish_startup_restore(), timeout=5)
    assert runner._startup_restore_in_progress is False

    # The next inbound event reads the flag at run_inbound's gate; with the gate
    # open it proceeds past the queueing branch rather than appending.
    late = MessageEvent(text="late", message_type=MessageType.TEXT,
                        source=make_restart_source(chat_id="late-chat"))
    await runner._handle_message(late)
    assert runner._startup_restore_queue == []


# ---------------------------------------------------------------------------
# Fresh-boot turn-machinery warm-up gate (#99373)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fresh_boot_gate_stays_closed_until_warmup_completes(monkeypatch):
    """#99373 regression: on a fresh boot (no resume_pending sessions) the
    inbound gate must NOT open while the turn-machinery warm-up is still
    running — a message in that window used to be served with a skeleton
    system prompt (no context tier, no tool schemas)."""
    runner, adapter = make_restart_runner()
    runner._startup_restore_in_progress = True
    runner._startup_restore_queue = []
    runner._startup_restore_tasks = []  # fresh boot: nothing to resume

    monkeypatch.setenv("HERMES_STARTUP_WARMUP_TIMEOUT", "5")

    warmup_done = asyncio.Event()
    runner._startup_warmup_task = asyncio.create_task(warmup_done.wait())

    handled: list[str] = []

    async def fake_handle_message(event: MessageEvent) -> None:
        handled.append(event.text)

    adapter.handle_message = fake_handle_message

    source = make_restart_source(chat_id="fresh-boot-chat")
    inbound = MessageEvent(
        text="early-bird", message_type=MessageType.TEXT, source=source
    )
    # Inbound during the warm-up window queues instead of dispatching.
    assert await runner._handle_message(inbound) is None
    assert runner._startup_restore_queue == [inbound]

    finish_task = asyncio.create_task(runner._finish_startup_restore())
    for _ in range(5):
        await asyncio.sleep(0)
    # Warm-up still running -> gate still closed, nothing dispatched.
    assert not finish_task.done()
    assert runner._startup_restore_in_progress is True
    assert handled == []

    warmup_done.set()
    await asyncio.wait_for(finish_task, timeout=5)

    # Gate opened only after warm-up; the queued message replayed.
    assert runner._startup_restore_in_progress is False
    assert handled == ["early-bird"]
    assert runner._startup_restore_queue == []


@pytest.mark.asyncio
async def test_wedged_warmup_cannot_hold_gate_shut_past_timeout(monkeypatch):
    """Availability bound (#99373 / #98473 premise): a wedged warm-up must
    not make the gateway permanently unavailable — the gate opens after the
    bounded wait and the warm-up continues in the background."""
    runner, _adapter = make_restart_runner()
    runner._startup_restore_in_progress = True
    runner._startup_restore_queue = []
    runner._startup_restore_tasks = []

    monkeypatch.setenv("HERMES_STARTUP_WARMUP_TIMEOUT", "0.1")

    never = asyncio.Event()
    wedged = asyncio.create_task(never.wait())
    runner._startup_warmup_task = wedged

    await asyncio.wait_for(runner._finish_startup_restore(), timeout=5)

    assert runner._startup_restore_in_progress is False
    assert not wedged.done()  # warm-up not cancelled, continues in background
    wedged.cancel()


@pytest.mark.asyncio
async def test_warmup_disabled_by_nonpositive_timeout(monkeypatch):
    """gateway_startup_warmup_timeout <= 0 restores historical lazy init."""
    runner, _adapter = make_restart_runner()
    runner._startup_restore_in_progress = True
    runner._startup_restore_queue = []
    runner._startup_restore_tasks = []

    monkeypatch.setenv("HERMES_STARTUP_WARMUP_TIMEOUT", "0")
    runner._start_startup_warmup()
    assert runner._startup_warmup_task is None

    await asyncio.wait_for(runner._finish_startup_restore(), timeout=5)
    assert runner._startup_restore_in_progress is False


# ---------------------------------------------------------------------------
# Shutdown banner wording
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_restart_notifies_home_channel_even_without_active_sessions():
    runner, adapter = make_restart_runner()
    runner._restart_requested = True
    runner.config.platforms[Platform.TELEGRAM].home_channel = HomeChannel(
        platform=Platform.TELEGRAM,
        chat_id="home-42",
        name="Ops Home",
    )

    await runner._notify_active_sessions_of_shutdown()

    assert len(adapter.sent) == 1
    assert "restarting" in adapter.sent[0] and "Send any message" in adapter.sent[0]


@pytest.mark.asyncio
async def test_restart_home_channel_notification_not_deduped_across_threads():
    runner, adapter = make_restart_runner()
    runner._restart_requested = True
    session_key = "agent:main:telegram:group:999"
    runner.session_store._entries[session_key] = MagicMock(
        origin=SessionSource(
            platform=Platform.TELEGRAM,
            chat_id="999",
            chat_type="group",
            user_id="u1",
            thread_id="topic-7",
        )
    )
    runner._running_agents[session_key] = MagicMock()
    runner.config.platforms[Platform.TELEGRAM].home_channel = HomeChannel(
        platform=Platform.TELEGRAM,
        chat_id="999",
        name="Ops Home",
    )

    await runner._notify_active_sessions_of_shutdown()

    assert len(adapter.sent) == 2
    assert adapter.sent_calls[0][2] == {"thread_id": "topic-7", "_interim_send": True}
    assert adapter.sent_calls[1][2] == {"_interim_send": True}


# ---------------------------------------------------------------------------
# Stuck-loop escalation integration
# ---------------------------------------------------------------------------


class TestStuckLoopEscalation:
    """The existing .restart_failure_counts counter (PR #7536) remains the
    single source of terminal escalation — no parallel counter on
    SessionEntry was added.  After the configured threshold, the startup
    path flips suspended=True which overrides resume_pending."""

    def test_escalation_via_stuck_loop_counter_overrides_resume_pending(
        self, tmp_path, monkeypatch
    ):
        """Simulate a session that keeps getting restart-interrupted and
        hits the stuck-loop threshold: next startup should force it to
        fresh-session despite resume_pending being set."""
        import json

        from gateway.run import GatewayRunner

        store = _make_store(tmp_path)
        source = _make_source()
        entry = store.get_or_create_session(source)
        store.mark_resume_pending(entry.session_key, reason="restart_timeout")

        # Simulate counter already at threshold (3 consecutive interrupted
        # restarts).  _suspend_stuck_loop_sessions will flip suspended=True.
        counts_file = tmp_path / ".restart_failure_counts"
        counts_file.write_text(json.dumps({entry.session_key: 3}))

        monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
        runner = object.__new__(GatewayRunner)
        runner.session_store = store

        suspended_count = GatewayRunner._suspend_stuck_loop_sessions(runner)
        assert suspended_count == 1
        assert store._entries[entry.session_key].suspended is True
        # resume_pending is still set on the entry, but suspended wins in
        # get_or_create_session so the next message still gets a new sid.
        second = store.get_or_create_session(source)
        assert second.session_id != entry.session_id
        assert second.auto_reset_reason == "suspended"


@pytest.mark.asyncio
async def test_auto_resume_sets_sentinel_before_task_execution():
    """Auto-resume must claim the session slot before the task starts.

    Regression for #45456: between ``asyncio.create_task()`` and the task's
    first await (where ``_process_message_background`` sets the real
    sentinel), an inbound message could arrive and spin up a duplicate
    AIAgent.  The fix pre-claims the slot so the inbound path sees it as
    occupied.
    """
    runner, adapter = make_restart_runner()
    source = make_restart_source(chat_id="race-chat")
    pending_entry = SessionEntry(
        session_key="agent:main:telegram:dm:race-chat",
        session_id="sid",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        origin=source,
        platform=Platform.TELEGRAM,
        chat_type="dm",
        resume_pending=True,
        resume_reason="restart_interrupted",
        last_resume_marked_at=datetime.now(),
    )
    runner.session_store._entries = {pending_entry.session_key: pending_entry}

    # Slow mock: hold the task open so we can inspect _running_agents
    # while it's in-flight.
    gate = asyncio.Event()

    async def _slow_handle(event):
        await gate.wait()

    adapter.handle_message = _slow_handle

    scheduled = runner._schedule_resume_pending_sessions()

    assert scheduled == 1
    # The sentinel must be set immediately — before the task starts executing.
    assert pending_entry.session_key in runner._running_agents
    assert runner._running_agents[pending_entry.session_key] is _AGENT_PENDING_SENTINEL
    assert runner._session_state(pending_entry.session_key).turn.started_ts

    # Release the task and let it complete.
    gate.set()
    await asyncio.sleep(0.05)

    # After the task completes, the sentinel should be cleaned up.
    assert pending_entry.session_key not in runner._running_agents


@pytest.mark.asyncio
async def test_auto_resume_runs_agent_exactly_once_through_full_path():
    """Full-path regression: the pre-claim must NOT make auto-resume a no-op.

    The two tests above mock ``adapter.handle_message`` outright, so they
    only prove the sentinel is set/cleaned around a stub — they never
    exercise the real dispatch chain.  This drives the production path
    end to end:

        _schedule_resume_pending_sessions
          -> _guarded_handle_message
            -> adapter.handle_message            (real)
              -> _process_message_background      (real)
                -> _handle_message                (real)

    The risk the pre-claim introduces is a *self-bounce*: the resume
    turn's own ``_handle_message`` sees the sentinel it pre-claimed at
    the early running-agent guard, queues the event into
    ``_pending_messages`` and returns ``None`` without running the
    agent.  The adapter's late-arrival drain (in
    ``_process_message_background``'s ``finally``) re-dispatches the
    queued event, and because the guard wrapper's ``finally`` releases
    the pre-claim before the spawned drain task starts, the agent runs
    exactly once.  This test locks that invariant in: the resume agent
    must run once — never zero (regression) and never twice (the bug
    the fix targets).
    """
    runner, adapter = make_restart_runner()
    source = make_restart_source(chat_id="full-path-chat")
    session_key = runner._session_key_for_source(source)
    pending_entry = SessionEntry(
        session_key=session_key,
        session_id="sid",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        origin=source,
        platform=Platform.TELEGRAM,
        chat_type="dm",
        resume_pending=True,
        resume_reason="restart_interrupted",
        last_resume_marked_at=datetime.now(),
    )
    runner.session_store._entries = {session_key: pending_entry}

    # Wire the REAL runner pipeline that _handle_message depends on.
    from gateway.run import GatewayRunner

    runner._handle_message = GatewayRunner._handle_message.__get__(
        runner, GatewayRunner
    )
    runner._release_running_agent_state = (
        GatewayRunner._release_running_agent_state.__get__(runner, GatewayRunner)
    )
    runner._check_slash_access = lambda *a, **k: None
    runner._begin_session_run_generation = lambda session_key: 1
    runner._is_session_run_current = lambda session_key, generation: True
    runner._invalidate_session_run_generation = lambda *a, **k: 0
    runner._claim_active_session_slot = lambda session_key, source: (object(), None)
    runner._post_turn_goal_continuation = AsyncMock()
    runner.session_store.get_or_create_session.return_value = None

    # Count how many times an actual agent run is started for this session.
    agent_runs: list[str] = []

    async def _fake_run(event, source, _quick_key, run_generation):
        agent_runs.append(_quick_key)
        return "RESUMED OK"

    runner._handle_message_with_agent = _fake_run

    # Route the adapter's real background pipeline at the real handler,
    # and stub the leaf send/typing calls so delivery is a no-op.
    adapter.set_message_handler(runner._handle_message)
    adapter.send = AsyncMock()
    adapter._keep_typing = AsyncMock()
    adapter._stop_typing_refresh = AsyncMock()
    adapter._send_with_retry = AsyncMock(
        return_value=SendResult(success=True, message_id="1")
    )
    adapter._run_processing_hook = AsyncMock()

    scheduled = runner._schedule_resume_pending_sessions()
    assert scheduled == 1
    # Pre-claim must be visible immediately.
    assert runner._running_agents.get(session_key) is _AGENT_PENDING_SENTINEL

    # Let the guarded task, the background task, and the late-arrival
    # drain task all settle.
    for _ in range(20):
        await asyncio.sleep(0.02)

    # Exactly one agent run for the resumed session — not zero (the
    # pre-claim did not swallow the resume) and not two (no duplicate).
    assert agent_runs == [session_key]
    # No leaked sentinel and no orphaned queued event.
    assert session_key not in runner._running_agents
    assert session_key not in getattr(adapter, "_pending_messages", {})


# ---------------------------------------------------------------------------
# Startup-restore inbound gate must be BOUNDED
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_startup_restore_gate_releases_when_resume_turn_outlives_timeout(
    monkeypatch,
):
    """A single slow boot-resume turn must not hold the inbound gate shut.

    While ``_startup_restore_in_progress`` is set, every inbound message is
    QUEUED instead of answered.  The gate is opened by
    ``_finish_startup_restore``, which waits on the synthetic boot
    auto-resume turns.  Without a bound, one pathologically long resumed
    turn holds the gate — and therefore every channel's inbound queue —
    for the entire duration of that turn.
    """
    monkeypatch.setenv("HERMES_STARTUP_RESTORE_DRAIN_TIMEOUT", "0.05")

    runner, adapter = make_restart_runner()
    runner._startup_restore_in_progress = True
    runner._startup_restore_queue = []
    runner._background_tasks = set()

    seen: list[str] = []
    never_finishes = asyncio.Event()

    async def slow_resume_turn() -> None:
        await never_finishes.wait()

    async def fake_handle_message(event: MessageEvent) -> None:
        seen.append(f"inbound:{event.text}")

    adapter.handle_message = fake_handle_message

    slow_task = asyncio.create_task(slow_resume_turn())
    runner._startup_restore_tasks = [slow_task]

    inbound = MessageEvent(
        text="hello",
        message_type=MessageType.TEXT,
        source=make_restart_source(chat_id="restore-chat"),
    )
    assert await runner._handle_message(inbound) is None
    assert runner._startup_restore_queue == [inbound]

    # The gate must release on the bound even though the resume turn is
    # still running.
    await asyncio.wait_for(runner._finish_startup_restore(), timeout=5)

    assert seen == ["inbound:hello"], (
        "startup-restore gate never released: queued inbound was not drained "
        "while a slow boot-resume turn was still running"
    )
    assert runner._startup_restore_queue == []
    assert runner._startup_restore_in_progress is False
    # The slow turn is NOT cancelled — it finishes in the background.
    assert not slow_task.done()

    never_finishes.set()
    await slow_task


@pytest.mark.asyncio
async def test_startup_restore_gate_releases_when_boot_path_send_hangs(
    monkeypatch,
):
    """A hung restart notification / obligation redelivery must not freeze inbound.

    Those sends used to run *before* ``_finish_startup_restore`` released the
    gate. A Telegram flood-control sleep on either call queued inbound on
    every platform for the full ``retry_after``.
    """
    monkeypatch.setenv("HERMES_STARTUP_RESTORE_DRAIN_TIMEOUT", "0.05")

    runner, adapter = make_restart_runner()
    runner._startup_restore_in_progress = True
    runner._startup_restore_queue = []
    runner._startup_restore_tasks = []
    runner._background_tasks = set()

    hung = asyncio.Event()

    async def never_returns(*_args, **_kwargs):
        await hung.wait()

    runner._send_restart_notification = never_returns
    runner._claim_pending_obligations = AsyncMock(return_value=[])
    runner._redeliver_claimed_obligations = AsyncMock(return_value=0)

    seen: list[str] = []

    async def fake_handle_message(event: MessageEvent) -> None:
        seen.append(f"inbound:{event.text}")

    adapter.handle_message = fake_handle_message

    inbound = MessageEvent(
        text="hello",
        message_type=MessageType.TEXT,
        source=make_restart_source(chat_id="restore-chat"),
    )
    assert await runner._handle_message(inbound) is None
    assert runner._startup_restore_queue == [inbound]

    await asyncio.wait_for(
        runner._await_startup_boot_sends(
            planned_restart_notification_pending=False,
        ),
        timeout=5,
    )
    await asyncio.wait_for(runner._finish_startup_restore(), timeout=5)

    assert seen == ["inbound:hello"], (
        "startup-restore gate never released: queued inbound was not drained "
        "while a boot-path send was still sleeping"
    )
    assert runner._startup_restore_queue == []
    assert runner._startup_restore_in_progress is False
    # The DB half (claim + resume clear) runs inline BEFORE the abandonable
    # send task, so it must have completed even though the boot send hung;
    # the network half never ran because the hung notification precedes it.
    runner._claim_pending_obligations.assert_awaited_once()
    runner._redeliver_claimed_obligations.assert_not_awaited()

    hung.set()
    leftover = [t for t in list(runner._background_tasks) if not t.done()]
    if leftover:
        await asyncio.wait(leftover)


@pytest.mark.asyncio
async def test_startup_boot_sends_still_run_when_they_finish_quickly(monkeypatch):
    """The bound must not skip restart notification or redelivery on a fast path."""
    monkeypatch.setenv("HERMES_STARTUP_RESTORE_DRAIN_TIMEOUT", "2")

    runner, _adapter = make_restart_runner()
    runner._background_tasks = set()
    runner._send_restart_notification = AsyncMock(return_value=None)
    runner._claim_pending_obligations = AsyncMock(return_value=[])
    runner._redeliver_claimed_obligations = AsyncMock(return_value=0)

    await runner._await_startup_boot_sends(
        planned_restart_notification_pending=False,
    )

    runner._send_restart_notification.assert_awaited_once()
    runner._claim_pending_obligations.assert_awaited_once()
    runner._redeliver_claimed_obligations.assert_awaited_once()
