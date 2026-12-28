"""A local chat (Desktop, TUI, CLI) whose turn exhausts compression stays the same chat: its history, its
project and its id, so a bigger model carries on where it was (#173654, #172717). A bot's DM lands in a
Bot Chat nobody may be watching, so that turn still moves it to a fresh session."""
import pytest

from gateway.config import GatewayConfig
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session_authority import SessionAuthority, initialize_session_authority
from gateway.session_contract import SessionActor
from gateway.session_local import create_local_session
from hermes_cli import projects_db
from persistence_assembly import close_stores_under
from tests.fixtures.storage_seed import seed_messages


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
