"""A turn that ends before any agent exists (signed out, launch refused) keeps what the user typed.

The transcript writer assumes a result without ``agent_persisted`` was already written by the agent.
A turn refused before the agent was built carried no flag, so nobody wrote the user's message: it
vanished on reload and the next turn never saw it, while an HTTP 401 a moment later kept it.
"""
import asyncio
from types import SimpleNamespace

from agent.turn_failure_copy import FAILED_TURN_DISPLAY_KIND
from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource, SessionStore
from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import transcript_rows


def test_signed_out_turn_keeps_the_users_message(tmp_path):
    from gateway.run import GatewayRunner
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext
    from hermes_cli.auth_constants import AuthError
    from tests.gateway.test_local_viewer_events_submit import _gateway_runner

    source = SessionSource(platform=Platform.TELEGRAM, chat_id="signed-out", user_id="u")
    turn_host = _gateway_runner()
    turn_host._resolve_session_agent_runtime.side_effect = AuthError(
        "Hermes is not logged into Nous Portal.", provider="nous", code="nous_auth_missing", relogin_required=True)

    async def check():
        store = SessionStore(tmp_path / "sessions", GatewayConfig())
        entry = store.get_or_create_session(source)
        sid = entry.session_id
        ctx = TurnContext(
            source=source, message="my long question", history=[], session_id=sid, session_key=entry.session_key,
            user_config={}, AIAgent=None, resolve_display_setting=lambda *_a: False,
            _run_still_current=lambda: True, _hooks_ref=SimpleNamespace(loaded_hooks=False))
        result = await asyncio.to_thread(TurnRunner(turn_host, ctx).run_sync)
        assert result["failed"] is True and "not logged into" in result["error"]

        runner = object.__new__(GatewayRunner)
        runner.session_store = store
        runner._session_db = object()  # a live handle: the absent-key default reads "already written"

        async def noop(*_args, **_kwargs):
            return None

        runner._refresh_agent_cache_message_count = noop
        await runner._hmwa_persist_turn_transcript(
            event=MessageEvent(text="my long question", source=source, message_id="m-1"),
            source=source, session_entry=entry, session_key=entry.session_key, agent_result=result,
            agent_messages=[], prepared=runner._PreparedTurn([], "", "my long question", None, None, None, sid, "o"),
            response=result["final_response"], agent_failed_early=True, hidden_reasoning_incomplete=False,
            is_context_overflow_failure=False)
        db = store._persistence_for_session_id(sid)
        rows = [m for m in transcript_rows(db, sid) if m["role"] != "session_meta"]
        close_stores_under(db.scope.profile_dir)
        return rows

    rows = asyncio.run(check())
    assert [m["role"] for m in rows] == ["user", "assistant"]
    assert rows[0]["content"] == "my long question" and rows[0]["platform_message_id"] == "m-1"
    assert rows[1]["display_kind"] == FAILED_TURN_DISPLAY_KIND
    # A reopened chat draws the error card from this row: without the reason only the notice is left.
    reason = rows[1]["display_metadata"]
    assert "not logged into" in reason["error"]
    assert (reason["error_surface"]["layer"], reason["error_surface"]["provider"]) == ("auth", "nous")


def test_refused_queued_message_is_saved_once_and_the_one_before_it_is_not_repeated(tmp_path, monkeypatch):
    """A runs, B is queued behind it, and the sign-in is gone by B's turn: B is stored, A is not again."""
    from hermes_cli.auth_constants import AuthError
    from tests.gateway.test_queued_followup_processing_hooks import (
        SESSION_KEY, HookRecordingAdapter, _install_fake_agent, _make_runner, _source, _TwoTurnAgent)

    _TwoTurnAgent.calls = []
    _install_fake_agent(monkeypatch, tmp_path, _TwoTurnAgent)
    adapter = HookRecordingAdapter()
    runner = _make_runner(adapter)
    resolve, turns = runner._resolve_session_agent_runtime, []

    def signed_out_on_the_second_turn(*args, **kwargs):
        turns.append(1)
        if len(turns) > 1:
            raise AuthError("Hermes is not logged into Nous Portal.", provider="nous", code="nous_auth_missing")
        return resolve(*args, **kwargs)

    runner._resolve_session_agent_runtime = signed_out_on_the_second_turn
    adapter._pending_messages[SESSION_KEY] = MessageEvent(text="B", source=_source(), message_id="b-1")

    async def check():
        store = runner.session_store = SessionStore(tmp_path / "sessions", GatewayConfig())
        entry = store.get_or_create_session(_source())
        sid = entry.session_id
        store.append_to_transcript(sid, {"role": "user", "content": "A"})
        store.append_to_transcript(sid, {"role": "assistant", "content": "done-1"})
        result = await runner._run_agent(
            message="A", context_prompt="", history=[], source=_source(), session_id=sid, session_key=SESSION_KEY)
        await runner._hmwa_persist_turn_transcript(
            event=MessageEvent(text="A", source=_source()), source=_source(), session_entry=entry,
            session_key=SESSION_KEY, agent_result=result, agent_messages=[],
            prepared=runner._PreparedTurn([], "", "A", None, None, None, sid, "o"), response=result["final_response"],
            agent_failed_early=bool(result.get("failed")), hidden_reasoning_incomplete=False,
            is_context_overflow_failure=False)
        db = store._persistence_for_session_id(sid)
        rows = [(m["role"], m["content"]) for m in transcript_rows(db, sid) if m["role"] != "session_meta"]
        close_stores_under(db.scope.profile_dir)
        return rows

    rows = asyncio.run(check())
    assert _TwoTurnAgent.calls == ["A"]
    assert rows[:3] == [("user", "A"), ("assistant", "done-1"), ("user", "B")]
    assert [role for role, _ in rows[3:]] == ["assistant"]


def test_message_stopped_before_its_agent_ran_stays_in_the_chat(tmp_path):
    """Stop during the wait for tool servers (or for the turn's lease): the message stays on screen marked as
    not processed, also as a chat's first one, and a resend reaches the model once, not beside its stopped
    twin. The live reply says it was not processed."""
    from agent.turn_facade_lease import STOPPED_BEFORE_START
    from gateway.run import GatewayRunner, _build_gateway_agent_history
    from gateway.session_results import execution_result
    from gateway.session_settlement_recovery import completion_payload
    from persistence.conversation.messages import TranscriptRead, TranscriptView
    from persistence.conversation.sessions import SessionQuery
    from tests.agent.test_replay_cleanup import _send, _SendAgent

    source = SessionSource(platform=Platform.LOCAL, chat_id="c", user_id="u")

    async def check():
        store = SessionStore(tmp_path / "sessions", GatewayConfig())
        sid = store.get_or_create_session(source).session_id
        runner = object.__new__(GatewayRunner)
        runner.session_store = store
        ctx = SimpleNamespace(session_id=sid, message="expanded text", persist_user_message="my question",
                              persist_user_timestamp=None, persist_user_display_kind=None, inbound_message_id=None,
                              persist_user_display_metadata=None, _interrupt_depth=0)
        result = {"final_response": STOPPED_BEFORE_START, "messages": [], "completed": False, "interrupted": True,
                  "agent_persisted": False, "turn_exit_reason": "stopped_before_start"}
        captured = {"result": dict(result)}
        token = execution_result.set(captured)
        try:
            await runner._hmwa_persist_unrun_turn(ctx, result)
        finally:
            execution_result.reset(token)
        db = store._persistence_for_session_id(sid)
        shown = [(m["role"], m["content"], (m["display_metadata"] or {}).get("content_refused"))
                 for m in transcript_rows(db, sid, TranscriptRead(view=TranscriptView.DISPLAY))]
        listed = [row.as_list_row()["id"] for row in db.sessions.list_sessions(SessionQuery(min_message_count=1))]
        history, _ = _build_gateway_agent_history(store.load_transcript(sid))
        request = _send(_SendAgent(), [*history, {"role": "user", "content": "my question"}])
        close_stores_under(db.scope.profile_dir)
        return request, shown, listed == [sid], completion_payload(
            {"admission_id": "a", "request_id": "r"}, {"outcome": "interrupted"}, STOPPED_BEFORE_START, captured)

    request, shown, listed, complete = asyncio.run(check())
    assert str(request).count("my question") == 1 and STOPPED_BEFORE_START not in str(request)
    assert shown == [("user", "my question", {"notice": STOPPED_BEFORE_START})]
    assert listed, "a new chat whose first message was stopped left the chat list"
    assert complete["status"] == "interrupted" and complete["text"] == STOPPED_BEFORE_START
