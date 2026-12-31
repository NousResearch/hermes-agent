"""A messaging chat whose turn no longer fits its model stays the same chat, as Desktop's does: same id, same
rows, the turn's own guidance and no "session auto-reset" claim. A conversation nobody can act on (a bot
peer's DM, a webhook route) still moves to a fresh session, or it would fail the same way forever (#9893)."""
import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import AsyncSessionStore, SessionSource, SessionStore
from persistence_assembly import close_stores_under
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "kept"), [
    ({"platform": Platform.TELEGRAM, "chat_type": "dm"}, True),
    ({"platform": Platform.TELEGRAM, "chat_type": "dm", "thread_id": "9"}, True),
    ({"platform": Platform.DISCORD, "chat_type": "group"}, True),
    ({"platform": Platform.SLACK, "chat_type": "group", "is_bot": True}, True),
    ({"platform": Platform.DISCORD, "chat_type": "dm", "is_bot": True}, False),
    ({"platform": Platform.WEBHOOK, "chat_type": "webhook"}, False),
], ids=["dm", "topic", "group", "a-bot-in-a-group", "a-bots-dm", "webhook"])
async def test_only_a_chat_nobody_can_act_on_resets_when_it_runs_out_of_context(tmp_path, route, kept):
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    runner = GatewayRunner(GatewayConfig())
    runner.session_store, runner._async_session_store = store, AsyncSessionStore(store)
    source = SessionSource(chat_id="42", user_id="7", **route)
    entry = store.get_or_create_session(source)
    db = store._persistence_for_session_id(entry.session_id)
    try:
        seed_messages(db, entry.session_id, {"role": "user", "content": "the plan"}, {"role": "assistant", "content": "noted"})
        before = transcript_rows(db, entry.session_id)

        response, after = await runner._hmwa_compression_exhaustion_reset(
            {"failed": True, "compression_exhausted": True, "messages": []}, "Too long for this model.",
            entry, entry.session_key, source, MessageEvent(text="is it done?", source=source, message_id="m-1"))

        assert (after.session_id == entry.session_id) is kept
        assert (store.lookup_by_session_key(entry.session_key).session_id == entry.session_id) is kept
        assert transcript_rows(db, entry.session_id) == before
        if kept:
            assert response == "Too long for this model."  # never announces a reset that did not happen
            assert db.sessions.get(entry.session_id).end_reason is None
    finally:
        close_stores_under(db.scope.profile_dir)
