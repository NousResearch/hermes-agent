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
