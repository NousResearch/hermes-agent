"""/archive in a messaging chat, through the real handler, SessionStore and SQLite store."""

from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionStore
from tests.fixtures.storage_seed import seed_messages
from tests.gateway.test_branch_thread_command import _discord_channel_source, _runner


@pytest.mark.asyncio
async def test_archive_hides_this_chat_and_starts_a_fresh_one(tmp_path):
    store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    try:
        source = _discord_channel_source()
        runner = _runner(store, None)
        runner._hm_stop_owner_turn = AsyncMock()
        runner._cleanup_old_agent_for_reset = AsyncMock()
        runner._fire_session_reset_hooks = AsyncMock()
        sessions = store.persistence.sessions
        old = store.get_or_create_session(source).session_id

        reply = await runner._handle_archive_command(MessageEvent(text="/archive", source=source))
        assert "Nothing to archive" in reply
        assert store.get_or_create_session(source).session_id == old

        seed_messages(store.persistence, old, {"role": "user", "content": "hello"},
                      {"role": "assistant", "content": "world"})
        reply = await runner._handle_archive_command(MessageEvent(text="/archive old stuff", source=source))

        fresh = store.get_or_create_session(source).session_id
        assert f"hermes sessions unarchive {old}" in reply
        assert fresh != old
        assert sessions.get(old).archived and not sessions.get(fresh).archived
        assert not sessions.get_title(fresh)
    finally:
        store.close_all_db_handles()
