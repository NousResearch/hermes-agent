"""A viewer can miss message.complete and reopen the same local conversation."""
import pytest

from gateway.config import GatewayConfig
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner, _context_overflow_reply
from gateway.session_authority import initialize_session_authority
from gateway.session_contract import SessionActor
from gateway.session_ingress import executing_admission
from gateway.session_local import create_local_session
from persistence_assembly import close_stores_under, open_persistence_reader, store_location
from tests.fixtures.storage_seed import seed_messages


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [
    "exhausted", "overflow", "escaped", "tool", "deferred", "other-input", "stale", "internal",
])
async def test_reopen_local_overflow(tmp_path, failure):
    runner = GatewayRunner(GatewayConfig())
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="overflow")
    db = authority.persistence
    token = executing_admission.set(True)
    try:
        actor = SessionActor("owner", "default", frozenset({"session:create", "session:read"}), "socket")
        ref = create_local_session(authority, actor, {"request_id": "r", "source": "gui",
            "cwd": str(tmp_path), "model": "fixture", "toolsets": []})
        live = authority.sessions[ref.session_id]
        entry = runner.session_store.lookup_by_session_key(live.route)
        sid, source = entry.session_id, live.source
        event = MessageEvent(text="this request", source=source, message_id="m", internal=failure == "internal")
        prepared = runner._PreparedTurn([], "", event.text, None, None, None, sid, "this-turn")
        rows = [
            {"role": "user", "content": "earlier"}, {"role": "assistant", "content": "done"},
            {"role": "user", "content": event.text, "display_metadata": {
                "gateway_input_owner": "earlier-turn" if failure == "other-input" else "this-turn"}},
        ]
        if failure == "tool":
            rows.extend([
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "t", "type": "function", "function": {"name": "tool", "arguments": "{}"}}]},
                {"role": "tool", "content": "ran", "tool_call_id": "t"},
            ])
        if failure == "stale":  # a delayed result after a different input arrived
            rows.extend([{"role": "assistant", "content": "finished"}, {"role": "user", "content": "new request"}])
        seed_messages(db, sid, *rows)
        result = {"failed": True, "failure_reason": "context_overflow", "messages": rows, "agent_persisted": True,
                  "compression_exhausted": failure in ("exhausted", "tool", "internal"), "compression_deferred": failure == "deferred",
                  "error": "input is too long: private provider payload"}
        for _ in range(2):  # delivery retried after the live failure frame was lost
            if failure == "escaped":
                await runner._hmwa_agent_error_reply(RuntimeError(result["error"]), event, source, entry, live.route, prepared)
                continue
            response, kept = await runner._hmwa_compression_exhaustion_reset(
                result, _context_overflow_reply(), entry, live.route, source, event)
            if failure == "internal":  # automated local deliveries still rotate after settlement
                assert live.route in authority.deferred_resets
                return
            assert kept.session_id == sid and live.route not in authority.deferred_resets
            assert response == _context_overflow_reply()
            await runner._hmwa_persist_turn_transcript(
                event=event, source=source, session_entry=kept, session_key=live.route, agent_result=result,
                agent_messages=rows, prepared=prepared, response=response, agent_failed_early=True,
                hidden_reasoning_incomplete=False, is_context_overflow_failure=True)

        with open_persistence_reader(store_location(db.scope)) as reopened:
            display = reopened.messages.read_resume_conversations(sid).display
        assert [m.content for m in display[:len(rows)]] == [r["content"] for r in rows]
        if failure in ("deferred", "other-input", "stale"):
            assert len(display) == len(rows)
            return
        assert len(display) == len(rows) + 1
        marker = display[-1]
        assert (marker.role, marker.display_kind) == ("assistant", "failed_turn")
        assert marker.display_metadata["error_surface"]["code"] == "context_overflow"
        assert marker.display_metadata["error_surface"]["retryable"] is False
        assert "private provider payload" not in str(marker)
        assert marker.content == _context_overflow_reply()
    finally:
        executing_admission.reset(token)
        close_stores_under(db.scope.profile_dir)
