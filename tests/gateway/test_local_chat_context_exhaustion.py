"""A local chat (Desktop, TUI, CLI) whose turn exhausts compression stays the same chat: its history, its
project and its id, so a bigger model carries on where it was (#173654, #172717). A bot's DM lands in a
Bot Chat nobody may be watching, so that turn still moves it to a fresh session."""
import asyncio

import pytest

from gateway.config import GatewayConfig
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner, _context_overflow_reply
from gateway.session_authority import SessionAuthority, initialize_session_authority
from gateway.session_contract import SessionActor
from gateway.session_local import create_local_session
from hermes_cli import projects_db
from persistence_assembly import close_stores_under, open_persistence_reader, store_location
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.mark.asyncio
@pytest.mark.parametrize(("message_id", "kept"), [("submission-1", True), ("bot:" + "a" * 32, False)],
                         ids=["the-users-prompt", "a-bots-dm"])
async def test_only_a_bots_dm_resets_a_local_chat_that_ran_out_of_context(tmp_path, monkeypatch, message_id, kept):
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    with projects_db.connect_closing() as conn:
        project = projects_db.create_project(conn, name="Launch", primary_path=str(tmp_path))
    runner = GatewayRunner(GatewayConfig())
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="fixture")
    try:
        user = SessionActor("uid:1000", "default", frozenset({"session:create", "session:read", "session:submit"}), "native")
        ref = create_local_session(authority, user, {
            "request_id": "chat", "source": "gui", "cwd": str(tmp_path), "model": "fixture", "toolsets": [],
            "project_id": project})
        store, chat = authority.persistence, ref.session_id
        seed_messages(store, chat, {"role": "user", "content": "the plan"}, {"role": "assistant", "content": "noted"})
        live = authority.sessions[chat]
        event = MessageEvent(text="is it done?", source=live.source, message_id=message_id, internal=not kept)

        response, entry = await runner._hmwa_compression_exhaustion_reset(
            {"failed": True, "compression_exhausted": True, "messages": []}, "Too long for this model.",
            runner.session_store.lookup_by_session_key(live.route), live.route, live.source, event)

        assert (entry.session_id == chat) is kept
        if kept:
            assert response == "Too long for this model."  # never announces a reset that did not happen
            assert [m.content for m in store.messages.read_resume_conversations(chat).model] == ["the plan", "noted"]
            row = store.sessions.get(chat)
            assert (row.project_id, row.end_reason) == (project, None)
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [
    "exhausted", "overflow", "escaped", "provider-400", "tool", "compressed", "deferred",
    "other-input", "stale", "internal", "bot",
])
async def test_reopening_a_local_overflow_closes_only_its_own_open_input(tmp_path, case):
    """The viewer missed message.complete. A repeated failure must not close a later prompt."""
    runner = GatewayRunner(GatewayConfig())
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="overflow")
    db = authority.persistence
    try:
        actor = SessionActor("owner", "default", frozenset({"session:create", "session:read"}), "socket")
        ref = create_local_session(authority, actor, {
            "request_id": "r", "source": "gui", "cwd": str(tmp_path), "model": "fixture", "toolsets": []})
        live = authority.sessions[ref.session_id]
        entry = runner.session_store.lookup_by_session_key(live.route)
        assert entry is not None
        sid, source = entry.session_id, live.source
        event = MessageEvent(text="this request", source=source, internal=case == "internal",
                             message_id="bot:" + "a" * 32 if case == "bot" else "submission-1")
        prepared = runner._PreparedTurn([], "", event.text, None, None, None, sid, "this-turn")
        rows = [
            {"role": "user", "content": "earlier"}, {"role": "assistant", "content": "done"},
            {"role": "user", "content": event.text, "display_metadata": {
                "gateway_input_owner": "earlier-turn" if case == "other-input" else "this-turn"}},
        ]
        if case == "tool":
            rows.extend([
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "t", "type": "function", "function": {"name": "tool", "arguments": "{}"}}]},
                {"role": "tool", "content": "ran", "tool_call_id": "t"},
            ])
        if case == "stale":
            rows.extend([{"role": "assistant", "content": "finished"}, {"role": "user", "content": "new request"}])
        target = sid
        if case == "compressed":  # the agent has continued on a child before the entry catches up
            target = seed_session(db, sid + "-child", "local", parent_session_id=sid)
            db.sessions.end(sid, "compression")
        seed_messages(db, target, *rows)
        result = {"failed": True, "messages": rows, "agent_persisted": True,
                  "compression_exhausted": case != "overflow", "compression_deferred": case == "deferred",
                  "error": "input is too long: private provider payload"}
        if case == "overflow":
            result["failure_reason"] = "context_overflow"

        async def deliver():
            if case in ("escaped", "provider-400"):
                error = RuntimeError(result["error"])
                if case == "provider-400":
                    # llama.cpp rejected a prompt just 200 tokens over its window (#170698).
                    class ContextSizeError(RuntimeError):
                        status_code = 400

                    error = ContextSizeError(
                        "request (131272 tokens) exceeds the available context size "
                        "(131072 tokens), try increasing it. private provider payload"
                    )
                return await runner._hmwa_agent_error_reply(error, event, source, entry, live.route, prepared)
            failed, hidden, overflow = runner._hmwa_classify_turn_failure(result, [], entry)
            await runner._hmwa_persist_turn_transcript(
                event=event, source=source, session_entry=entry, session_key=live.route, agent_result=result,
                agent_messages=rows, prepared=prepared, response=_context_overflow_reply(),
                agent_failed_early=failed, hidden_reasoning_incomplete=hidden, is_context_overflow_failure=overflow)

        await asyncio.gather(deliver(), deliver())
        location = store_location(db.scope)
        assert location is not None
        with open_persistence_reader(location) as reopened:
            display = reopened.messages.read_resume_conversations(target).display
        assert [m.content for m in display[:len(rows)]] == [r["content"] for r in rows]
        if case in ("deferred", "other-input", "stale", "internal", "bot"):
            assert len(display) == len(rows)
            return
        assert len(display) == len(rows) + 1
        marker = display[-1]
        assert (marker.role, marker.display_kind) == ("assistant", "failed_turn")
        assert marker.display_metadata["error_surface"]["code"] == "context_overflow"
        assert marker.display_metadata["error_surface"]["retryable"] is False
        assert "private provider payload" not in str(marker)
        assert marker.content == _context_overflow_reply()

        # A display-only notice would let replay join the failed input to the next prompt.
        seed_messages(db, target, {"role": "user", "content": "independent question",
                                   "display_metadata": {"gateway_input_owner": "next-turn"}})
        await deliver()  # a late retry must leave that new input open
        with open_persistence_reader(location) as reopened:
            replay = reopened.messages.read_resume_conversations(target).model
        assert [(m.role, m.content) for m in replay[-2:]] == [
            ("assistant", marker.content), ("user", "independent question"),
        ]
    finally:
        close_stores_under(db.scope.profile_dir)
