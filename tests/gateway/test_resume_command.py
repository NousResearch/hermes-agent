"""Tests for /resume gateway slash command.

Tests the _handle_resume_command handler (switch to a previously-named session)
across gateway messenger platforms.
"""

import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource, build_session_key
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session


def _make_event(text="/resume", platform=Platform.TELEGRAM,
                user_id="12345", chat_id="67890"):
    """Build a MessageEvent for testing."""
    source = SessionSource(
        platform=platform,
        user_id=user_id,
        chat_id=chat_id,
        user_name="testuser",
    )
    return MessageEvent(text=text, source=source)


def _session_key_for_event(event):
    """Get the session key that build_session_key produces for an event."""
    return build_session_key(event.source)


# Storage interface handles the tests opened; closed after each test.
_STORAGE_HANDLES = []


@pytest.fixture(autouse=True)
def _close_storage_handles():
    yield
    while _STORAGE_HANDLES:
        _STORAGE_HANDLES.pop().close()


def _storage_handle(home):
    """A storage interface handle on ``home``'s state.db, closed after the test."""
    from persistence_assembly import open_persistence, profile_scope

    _STORAGE_HANDLES.append(open_persistence(profile_scope(home=home)))
    return _STORAGE_HANDLES[-1]


def _make_runner(session_db=None, current_session_id="current_session_001",
                 event=None):
    """Create a bare GatewayRunner with a mock session_store and an optional storage handle."""
    from gateway.run import GatewayRunner

    class _Runner(GatewayRunner):
        persistence = None  # the storage interface handle ``session_db``, set below

    runner = object.__new__(_Runner)
    runner.adapters = {}
    runner.config = SimpleNamespace(platforms={})
    runner._voice_mode = {}
    # Gateway holds the storage interface handle on the state.db.
    runner._session_db = runner.persistence = session_db
    runner._running_agents = {}
    runner._is_user_authorized = lambda _source: True

    # Compute the real session key if an event is provided
    session_key = build_session_key(event.source) if event else "agent:main:telegram:dm"

    # Mock session_store that returns a session entry with a known session_id
    mock_session_entry = MagicMock()
    mock_session_entry.session_id = current_session_id
    mock_session_entry.session_key = session_key
    mock_store = MagicMock()
    mock_store.get_or_create_session.return_value = mock_session_entry
    mock_store.load_transcript.return_value = []
    mock_store.switch_session.return_value = mock_session_entry
    runner.session_store = mock_store

    return runner


# ---------------------------------------------------------------------------
# _handle_resume_command
# ---------------------------------------------------------------------------


class TestHandleResumeCommand:
    """Tests for GatewayRunner._handle_resume_command."""


    @pytest.mark.asyncio
    async def test_list_named_sessions_when_no_arg(self, tmp_path):
        """With no argument, lists recently titled sessions."""
        db = _storage_handle(tmp_path)
        event = _make_event(text="/resume")
        lane_key = _session_key_for_event(event)
        seed_session(
            db, "sess_001", "telegram", session_key=lane_key,
            user_id="12345", chat_id="67890",
        )
        seed_session(
            db, "sess_002", "telegram", session_key=lane_key,
            user_id="12345", chat_id="67890",
        )
        db.sessions.set_title("sess_001", "Research")
        db.sessions.set_title("sess_002", "Coding")

        runner = _make_runner(session_db=db, event=event)
        result = await runner._handle_resume_command(event)
        assert "Research" in result
        assert "Coding" in result
        assert "1." in result
        assert "2." in result
        assert "/resume 1" in result
        db.close()


    @pytest.mark.asyncio
    async def test_resume_other_session_notices_paused_messages_left_behind(self, tmp_path, monkeypatch):
        """A /resume route switch must tell the chat about queued messages left behind (#145177)."""
        db = _storage_handle(tmp_path)
        seed_session(db, "saved_session", "telegram", user_id="12345", chat_id="67890")
        db.sessions.set_title("saved_session", "Earlier Work")
        seed_session(db, "paused_session", "telegram", user_id="12345", chat_id="67890")

        async def count_paused(_runner, session_id):
            assert session_id == "paused_session"  # must inspect the departed route, not the target
            return 2

        monkeypatch.setattr("gateway.slash_commands_session.paused_followers", count_paused)
        event = _make_event(text="/resume Earlier Work")
        runner = _make_runner(session_db=db, current_session_id="paused_session", event=event)

        reply = await runner._handle_resume_command(event)

        assert "Earlier Work" in reply
        assert "2 message" in reply and "/resume paused_session" in reply
        assert "/discard" in reply
        runner.session_store.switch_session.assert_called_once()
        db.close()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("platform, chat_type", [(Platform.TELEGRAM, "dm"), (Platform.MATRIX, "group")])
    async def test_refused_session_reads_like_a_missing_one(self, tmp_path, platform, chat_type):
        """Naming another user's session, by title or id, must not confirm that it exists; a
        configured admin, who can list every session, is still told why it was refused."""
        db = _storage_handle(tmp_path)
        seed_session(db, "other_users_sid", platform.value, user_id="99999", chat_id="55555", chat_type=chat_type)
        db.sessions.set_title("other_users_sid", "Quarterly Plan")

        async def reply(name, admin=False):
            event = _make_event(text=f"/resume {name}", platform=platform)
            runner = _make_runner(session_db=db, current_session_id="current", event=event)
            runner._resume_caller_is_admin = lambda _source: admin
            answer = await runner._handle_resume_command(event)
            runner.session_store.switch_session.assert_not_called()
            return answer.replace(name, "NAME")

        missing = await reply("No Such Title")
        assert "No session found" in missing
        assert await reply("Quarterly Plan") == await reply("other_users_sid") == missing
        if platform is Platform.TELEGRAM:
            assert "different user or chat" in await reply("Quarterly Plan", admin=True)
        db.close()

    @pytest.mark.asyncio
    async def test_resume_clears_session_model_overrides(self, tmp_path):
        """Resume must not carry a previous session's /model override into the
        restored conversation, while leaving other chats' overrides intact (#10702)."""
        db = _storage_handle(tmp_path)
        seed_session(db, "old_session_abc", "telegram", user_id="12345", chat_id="67890")
        db.sessions.set_title("old_session_abc", "My Project")
        seed_session(db, "current_session_001", "telegram", user_id="12345", chat_id="67890")

        event = _make_event(text="/resume My Project")
        runner = _make_runner(session_db=db, current_session_id="current_session_001",
                              event=event)
        key = _session_key_for_event(event)
        runner._session_model_overrides = {
            key: {"model": "gpt-5", "provider": "openai"},
            "agent:main:telegram:dm:other": {"model": "keep-me"},
        }
        runner._pending_model_notes = {
            key: "[Note: switched to gpt-5]",
            "agent:main:telegram:dm:other": "[Note: keep-me]",
        }

        await runner._handle_resume_command(event)
        assert runner.session_store.switch_session.call_args.kwargs["preserve_prompt_pin"] is False
        # The resumed chat's override + pending note are cleared...
        assert key not in runner._session_model_overrides
        assert key not in runner._pending_model_notes
        # ...but an unrelated chat's state is untouched.
        assert runner._session_model_overrides["agent:main:telegram:dm:other"] == {"model": "keep-me"}
        assert runner._pending_model_notes["agent:main:telegram:dm:other"] == "[Note: keep-me]"
        db.close()

    @pytest.mark.asyncio
    async def test_resume_clears_last_resolved_model(self, tmp_path):
        """Resume must also clear the resumed chat's cached last-resolved
        model, so the restored conversation re-resolves from current config
        instead of a value cached before the switch (mirrors /new and the
        compression-exhausted auto-reset, #58403), while leaving other
        chats' cache entries intact."""
        db = _storage_handle(tmp_path)
        seed_session(db, "old_session_abc", "telegram", user_id="12345", chat_id="67890")
        db.sessions.set_title("old_session_abc", "My Project")
        seed_session(db, "current_session_001", "telegram", user_id="12345", chat_id="67890")

        event = _make_event(text="/resume My Project")
        runner = _make_runner(session_db=db, current_session_id="current_session_001",
                              event=event)
        key = _session_key_for_event(event)
        runner._session_state(key).conversation.last_resolved_model = "gpt-5"
        runner._session_state("agent:main:telegram:dm:other").conversation.last_resolved_model = "keep-me"

        await runner._handle_resume_command(event)
        assert not runner._session_state(key).conversation.last_resolved_model
        assert runner._session_state("agent:main:telegram:dm:other").conversation.last_resolved_model == "keep-me"
        db.close()


    @pytest.mark.asyncio
    async def test_resume_follows_compression_continuation(self, tmp_path):
        """Gateway /resume should reopen the live descendant after compression."""
        db = _storage_handle(tmp_path)
        seed_session(db, "compressed_root", "telegram", user_id="12345", chat_id="67890")
        db.sessions.set_title("compressed_root", "Compressed Work")
        db.sessions.end("compressed_root", "compression")
        seed_session(db, "compressed_child", "telegram", user_id="12345", chat_id="67890", parent_session_id="compressed_root")
        seed_messages(db, "compressed_child", {"role": "user", "content": "hello from continuation"})
        seed_session(db, "current_session_001", "telegram", user_id="12345", chat_id="67890")

        event = _make_event(text="/resume Compressed Work")
        runner = _make_runner(
            session_db=db,
            current_session_id="current_session_001",
            event=event,
        )
        runner.session_store.load_transcript.side_effect = (
            lambda session_id: [{"role": "user", "content": "hello from continuation"}]
            if session_id == "compressed_child"
            else []
        )

        result = await runner._handle_resume_command(event)
        assert "(1 message)" in result
        call_args = runner.session_store.switch_session.call_args
        assert call_args[0][1] == "compressed_child"
        runner.session_store.load_transcript.assert_called_with("compressed_child")
        db.close()


    @pytest.mark.asyncio
    async def test_resume_evicts_cached_agent(self, tmp_path):
        """Gateway /resume evicts the cached AIAgent so the next message
        rebuilds with the correct session_id end-to-end — mirrors /branch
        and /reset. Without this, the cached agent's memory provider keeps
        writing into the wrong session. See #6672.
        """
        import threading
        db = _storage_handle(tmp_path)
        seed_session(db, "old_session", "telegram", user_id="12345", chat_id="67890")
        db.sessions.set_title("old_session", "Old Work")
        seed_session(db, "current_session_001", "telegram", user_id="12345", chat_id="67890")

        event = _make_event(text="/resume Old Work")
        runner = _make_runner(session_db=db, current_session_id="current_session_001",
                              event=event)
        # Seed the cache with a fake agent
        real_key = _session_key_for_event(event)
        runner._agent_cache = {real_key: (MagicMock(), object())}
        runner._agent_cache_lock = threading.RLock()

        await runner._handle_resume_command(event)

        assert real_key not in runner._agent_cache
        db.close()


    @pytest.mark.asyncio
    async def test_resume_stops_the_left_sessions_async_rewake_hooks(self, tmp_path, monkeypatch):
        """The session /resume leaves ends without a finalize hook: its async_rewake hooks must stop
        waiting (and taking what they wait on) for a conversation nobody looks at."""
        from agent import shell_hooks
        cancelled = []
        monkeypatch.setattr(shell_hooks, "cancel_session", lambda ids: cancelled.append(tuple(ids)))
        db = _storage_handle(tmp_path)
        event = _make_event(text="/resume Old Work")
        lane_key = _session_key_for_event(event)
        for sid in ("old_session", "current_session_001"):
            seed_session(db, sid, "telegram", session_key=lane_key, user_id="12345", chat_id="67890")
        db.sessions.set_title("old_session", "Old Work")
        runner = _make_runner(session_db=db, current_session_id="current_session_001", event=event)

        await runner._handle_resume_command(event)

        assert cancelled == [("current_session_001",)]
        db.close()

    @pytest.mark.asyncio
    async def test_bare_resume_lists_exact_lane_before_limit(self, tmp_path):
        db = _storage_handle(tmp_path)
        event = _make_event(text="/resume")
        lane_key = _session_key_for_event(event)
        for i in range(3):
            sid = f"lane_{i}"
            seed_session(
                db, sid, "telegram", session_key=lane_key,
                user_id="12345", chat_id="67890",
            )
            db.sessions.set_title(sid, f"Lane Work {i}")
        for i in range(12):
            sid = f"foreign_{i}"
            seed_session(
                db, sid, "telegram",
                session_key=f"agent:main:telegram:dm:foreign-{i}",
                user_id=f"foreign-user-{i}", chat_id=f"foreign-{i}",
            )
            db.sessions.set_title(sid, f"Foreign Work {i}")

        runner = _make_runner(session_db=db, event=event)
        result = await runner._handle_resume_command(event)

        assert "Lane Work 0" in result
        assert "Lane Work 1" in result
        assert "Lane Work 2" in result
        assert "Foreign Work" not in result
        db.close()

    @pytest.mark.asyncio
    async def test_bare_resume_ranks_lineages_by_last_activity(self, tmp_path):
        """A lineage whose root started days ago but was touched last must lead the list: the
        picker ranks by lineage activity, not root ``started_at`` (#114271)."""
        db = _storage_handle(tmp_path)
        event = _make_event(text="/resume")
        lane_key = _session_key_for_event(event)
        t0 = time.time() - 5 * 86400
        for sid, started, active in (("old_root", t0, t0 + 4 * 86400), ("new_root", t0 + 86400, t0 + 86400 + 60)):
            seed_session(db, sid, "telegram", session_key=lane_key, user_id="12345", chat_id="67890")
            seed_messages(db, sid, {"role": "user", "content": "hi"})
            raw_holder(db)._execute_write(lambda conn: (
                conn.execute("UPDATE sessions SET started_at=?, last_activity_at=? WHERE id=?", (started, active, sid)),
                conn.execute("UPDATE messages SET timestamp=? WHERE session_id=?", (active, sid))))
        db.sessions.set_title("old_root", "Old But Active")
        db.sessions.set_title("new_root", "Newer But Idle")

        runner = _make_runner(session_db=db, event=event)
        result = await runner._handle_resume_command(event)

        assert result.index("Old But Active") < result.index("Newer But Idle")
        db.close()

    @pytest.mark.asyncio
    async def test_bare_resume_admin_all_preserves_same_platform_widening(self, tmp_path):
        db = _storage_handle(tmp_path)
        event = _make_event(text="/resume --all")
        seed_session(
            db, "other_lane", "telegram",
            session_key="agent:main:telegram:dm:other",
            user_id="other-user", chat_id="other",
        )
        db.sessions.set_title("other_lane", "Other Lane Work")

        runner = _make_runner(session_db=db, event=event)
        runner._resume_caller_is_admin = lambda _source: True
        result = await runner._handle_resume_command(event)

        assert "Other Lane Work" in result
        db.close()

    @pytest.mark.asyncio
    async def test_numeric_resume_fallback_uses_exact_lane_candidates(self, tmp_path):
        db = _storage_handle(tmp_path)
        event = _make_event(text="/resume 2")
        lane_key = _session_key_for_event(event)
        seed_session(
            db, "lane_older", "telegram", session_key=lane_key,
            user_id="12345", chat_id="67890",
        )
        db.sessions.set_title("lane_older", "Lane Older")
        seed_session(
            db, "lane_newer", "telegram", session_key=lane_key,
            user_id="12345", chat_id="67890",
        )
        db.sessions.set_title("lane_newer", "Lane Newer")
        for i in range(12):
            sid = f"foreign_{i}"
            seed_session(
                db, sid, "telegram",
                session_key=f"agent:main:telegram:dm:foreign-{i}",
                user_id=f"foreign-user-{i}", chat_id=f"foreign-{i}",
            )
            db.sessions.set_title(sid, f"Foreign Work {i}")
        seed_session(
            db, "current_session_001", "telegram", session_key=lane_key,
            user_id="12345", chat_id="67890",
        )

        runner = _make_runner(
            session_db=db, current_session_id="current_session_001", event=event
        )
        await runner._handle_resume_command(event)
        runner.session_store.switch_session.assert_called_once()
        assert runner.session_store.switch_session.call_args[0][1] == "lane_older"
        db.close()

    @pytest.mark.asyncio
    async def test_bare_resume_normalizes_telegram_lobby_source_to_bound_topic(
        self, tmp_path
    ):
        db = _storage_handle(tmp_path)
        event = _make_event(text="/resume")
        topic_source = SessionSource(
            platform=Platform.TELEGRAM,
            user_id="12345",
            chat_id="67890",
            chat_type="dm",
            thread_id="topic-42",
        )
        topic_key = build_session_key(topic_source)
        seed_session(
            db, "topic_session", "telegram", session_key=topic_key,
            user_id="12345", chat_id="67890", chat_type="dm",
            thread_id="topic-42",
        )
        db.sessions.set_title("topic_session", "Recovered Topic Work")
        db.routing.enable_topic_mode(chat_id="67890", user_id="12345")
        db.routing.bind_topic(
            chat_id="67890",
            thread_id="topic-42",
            user_id="12345",
            session_key=topic_key,
            session_id="topic_session",
        )
        lobby_key = _session_key_for_event(event)
        seed_session(
            db, "lobby_session", "telegram", session_key=lobby_key,
            user_id="12345", chat_id="67890", chat_type="dm",
        )
        db.sessions.set_title("lobby_session", "Lobby Work")

        runner = _make_runner(session_db=db, event=event)
        result = await runner._handle_resume_command(event)

        assert "Recovered Topic Work" in result
        assert "Lobby Work" not in result
        db.close()


class TestResumeListingNumbers:
    """`/resume <words> <n>` resumes row n of the `/resume <words>` listing it printed."""

    @pytest.mark.asyncio
    async def test_full_listing_number_resumes_an_unnamed_row(self, tmp_path):
        db = _storage_handle(tmp_path)
        lane_key = _session_key_for_event(_make_event(text="/resume full"))
        for sid in ("named_older", "unnamed_newer", "current_session_001"):
            seed_session(db, sid, "telegram", session_key=lane_key, user_id="12345", chat_id="67890")
            seed_messages(db, sid, {"role": "user", "content": f"hello from {sid}"})
        db.sessions.set_title("named_older", "Named Older")

        listing_event = _make_event(text="/resume full")
        listing = await _make_runner(session_db=db, event=listing_event)._handle_resume_command(listing_event)
        assert "• **—** (current)" in listing
        assert "1. **—** — `unnamed_newer`" in listing
        assert "2. **Named Older**" in listing
        assert "`/resume full 1`" in listing  # the footer's example re-runs this listing

        pick = _make_event(text="/resume full 1")
        runner = _make_runner(session_db=db, event=pick)
        await runner._handle_resume_command(pick)
        assert runner.session_store.switch_session.call_args[0][1] == "unnamed_newer"
        db.close()


    @pytest.mark.asyncio
    async def test_listing_speaks_the_configured_language(self, tmp_path, monkeypatch):
        from agent import i18n
        db = _storage_handle(tmp_path)
        lane_key = _session_key_for_event(_make_event(text="/resume"))
        for sid in ("named_older", "current_session_001"):
            seed_session(db, sid, "telegram", session_key=lane_key, user_id="12345", chat_id="67890")
            seed_messages(db, sid, {"role": "user", "content": f"hello from {sid}"})
        db.sessions.set_title("named_older", "Named Older")
        monkeypatch.setenv("HERMES_LANGUAGE", "de")
        i18n.reset_language_cache()
        try:
            event = _make_event(text="/resume full")
            listing = await _make_runner(session_db=db, event=event)._handle_resume_command(event)
        finally:
            monkeypatch.delenv("HERMES_LANGUAGE")
            i18n.reset_language_cache()
        assert "(aktuell)" in listing
        assert "Fortsetzen: `/resume full 1`" in listing
        assert "Mehr: `/resume all`" in listing
        db.close()


class TestHandleSessionsCommand:
    """The /resume listing forms (all, full, search) that replaced /sessions."""

    @pytest.mark.asyncio
    async def test_sessions_full_keeps_legacy_reset_child_after_parent_resume(
        self, tmp_path
    ):
        import json

        from gateway.config import GatewayConfig
        from gateway.session import AsyncSessionStore, SessionStore

        event = _make_event(text="/resume full")
        store = SessionStore(
            sessions_dir=tmp_path / "sessions",
            config=GatewayConfig(),
        )
        db = store.persistence
        assert db is not None

        root = store.get_or_create_session(event.source)
        root_id = root.session_id
        db.sessions.set_title(root_id, "Legacy reset parent")
        child = store.reset_session(root.session_key)
        assert child is not None
        child_id = child.session_id
        db.sessions.set_title(child_id, "Legacy reset child")
        # Reproduce the on-disk shape from before _reset_from existed.
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE sessions SET model_config = NULL WHERE id = ?",
            (child_id,),
        ))

        runner = _make_runner(session_db=None, event=event)
        runner.session_store = store
        runner._async_session_store = AsyncSessionStore(store)
        runner._session_db = runner.persistence = db

        before_resume = await runner._handle_resume_command(event)
        assert "Legacy reset parent" in before_resume

        switched = store.switch_session(root.session_key, root_id)
        assert switched is not None
        after_resume = await runner._handle_resume_command(event)

        assert "Legacy reset child" in after_resume
        # The parent is now the CURRENT session: since #68547 it stays in the
        # listing with a "(current)" marker instead of being hidden.
        assert "**Legacy reset parent** (current)" in after_resume
        child_row = session_row(db, child_id)
        assert child_row is not None
        assert json.loads(child_row["model_config"])["_reset_from"] == root_id
        store.close_all_db_handles()

    @pytest.mark.asyncio
    async def test_sessions_full_lists_conversations_created_by_gateway_resets(
        self, tmp_path
    ):
        import json

        from gateway.config import GatewayConfig
        from gateway.session import AsyncSessionStore, SessionStore

        event = _make_event(text="/resume full")
        store = SessionStore(
            sessions_dir=tmp_path / "sessions",
            config=GatewayConfig(),
        )
        db = store.persistence
        assert db is not None

        entry = store.get_or_create_session(event.source)
        db.sessions.set_title(entry.session_id, "Greeting via Telegram")
        for title in (
            "Store memories with priority",
            "Extract AI news to Telegram",
            "Current Telegram work",
        ):
            previous_id = entry.session_id
            entry = store.reset_session(entry.session_key)
            assert entry is not None
            db.sessions.set_title(entry.session_id, title)
            reset_row = session_row(db, entry.session_id)
            assert reset_row is not None
            assert json.loads(reset_row["model_config"])["_reset_from"] == previous_id

        # The gateway creates the identity row before the agent exists. Its
        # first-turn create_session upsert must enrich the marker-only config,
        # while later bare/retry upserts must not replace the established data.
        seed_session(
            db, entry.session_id,
            "telegram",
            model_config={"max_iterations": 60},
        )
        enriched = json.loads(session_row(db, entry.session_id)["model_config"])
        assert enriched == {
            "max_iterations": 60,
            "_reset_from": previous_id,
        }
        seed_session(
            db, entry.session_id,
            "telegram",
            model_config={"max_iterations": 999},
        )
        assert json.loads(session_row(db, entry.session_id)["model_config"]) == enriched

        runner = _make_runner(session_db=None, event=event)
        runner.session_store = store
        runner._async_session_store = AsyncSessionStore(store)
        runner._session_db = runner.persistence = db

        result = await runner._handle_resume_command(event)

        assert "Greeting via Telegram" in result
        assert "Store memories with priority" in result
        assert "Extract AI news to Telegram" in result
        # The live tip is the current session — listed with the marker since
        # #68547 rather than hidden.
        assert "**Current Telegram work** (current)" in result
        store.close_all_db_handles()

    @pytest.mark.asyncio
    async def test_sessions_busy_platform_lists_exact_lane_and_excludes_current_tip(
        self, tmp_path
    ):
        db = _storage_handle(tmp_path)
        event = _make_event(text="/resume")
        lane_key = _session_key_for_event(event)
        for i in range(11):
            sid = f"lane_root_{i}"
            seed_session(
                db, sid, "telegram", session_key=lane_key,
                user_id="12345", chat_id="67890",
            )
            db.sessions.set_title(sid, f"Lane Work {i}")

        seed_session(
            db, "current_root", "telegram", session_key=lane_key,
            user_id="12345", chat_id="67890",
        )
        db.sessions.set_title("current_root", "Current compressed root")
        db.sessions.end("current_root", "compression")
        seed_session(
            db, "current_tip", "telegram", session_key=lane_key,
            user_id="12345", chat_id="67890", parent_session_id="current_root",
        )
        db.sessions.set_title("current_tip", "Current compressed tip")

        for i in range(60):
            sid = f"foreign_{i}"
            seed_session(
                db, sid, "telegram",
                session_key=f"agent:main:telegram:dm:foreign-{i}",
                user_id=f"foreign-user-{i}", chat_id=f"foreign-{i}",
            )
            db.sessions.set_title(sid, f"Foreign Work {i}")

        runner = _make_runner(
            session_db=db, current_session_id="current_tip", event=event
        )
        result = await runner._handle_resume_command(event)

        # The current tip now occupies one of the 10 slots with a marker
        # (#68547) instead of being hidden; its compressed-away root stays out.
        assert "**Current compressed tip** (current)" in result
        assert result.count("Lane Work") == 9
        assert "`lane_root_2`" in result
        assert "`lane_root_1`" not in result
        assert "`lane_root_0`" not in result
        assert "Foreign Work" not in result
        assert "current_root" not in result
        db.close()


    @pytest.mark.asyncio
    async def test_sessions_admin_all_preserves_cross_origin_widening(self, tmp_path):
        db = _storage_handle(tmp_path)
        event = _make_event(text="/resume all")
        lane_key = _session_key_for_event(event)
        seed_session(
            db, "tg_named", "telegram", session_key=lane_key,
            user_id="12345", chat_id="67890",
        )
        db.sessions.set_title("tg_named", "Telegram Work")
        seed_session(
            db, "discord_named", "discord",
            session_key="agent:main:discord:dm:other",
            user_id="other-user", chat_id="other",
        )
        db.sessions.set_title("discord_named", "Discord Work")

        runner = _make_runner(session_db=db, event=event)
        runner._resume_caller_is_admin = lambda _source: True
        result = await runner._handle_resume_command(event)

        assert "Telegram Work" in result
        assert "Discord Work" in result
        db.close()


    @pytest.mark.asyncio
    async def test_sessions_all_does_not_leak_cross_origin_for_non_admin(self, tmp_path):
        """`/sessions all` from a non-admin caller must stay scoped to the
        caller's own origin — it must NOT enumerate other origins' sessions
        (the enumeration half of the /resume IDOR). Cross-origin listing is
        gated behind an explicitly-configured admin, which the default test
        config is not."""
        db = _storage_handle(tmp_path)
        event = _make_event(text="/resume all full")
        lane_key = _session_key_for_event(event)
        seed_session(
            db, "tg_named", "telegram", session_key=lane_key,
            user_id="12345", chat_id="67890",
        )
        db.sessions.set_title("tg_named", "Telegram Work")
        seed_session(db, "discord_unnamed", "discord")  # other origin
        seed_messages(db, "discord_unnamed", {"role": "user", "content": "discord first prompt"})

        runner = _make_runner(session_db=db, event=event)

        result = await runner._handle_resume_command(event)

        # Caller's own (telegram) session is shown; the cross-origin (discord)
        # session is NOT leaked even with `all`.
        assert "Telegram Work" in result
        assert "discord_unnamed" not in result
        assert "Discord" not in result
        db.close()

    @pytest.mark.asyncio
    async def test_sessions_search_finds_older_titled_session(self, tmp_path):
        """`/sessions search <query>` matches titles beyond the recent-10 list
        and orders by activity, keeping the caller's own scope."""
        db = _storage_handle(tmp_path)
        event = _make_event(text="/resume search an94")
        lane_key = _session_key_for_event(event)
        # Bury the target under newer sessions so a plain listing misses it.
        seed_session(
            db, "target_an94", "telegram", session_key=lane_key,
            user_id="12345", chat_id="67890",
        )
        db.sessions.set_title("target_an94", "AN-94 Prestige Barrel Build #2")
        for i in range(12):
            sid = f"filler_{i}"
            seed_session(
                db, sid, "telegram", session_key=lane_key,
                user_id="12345", chat_id="67890",
            )
            db.sessions.set_title(sid, f"Filler {i}")

        runner = _make_runner(session_db=db, event=event)
        result = await runner._handle_resume_command(event)

        assert "AN-94 Prestige Barrel Build #2" in result
        assert "target_an94" in result
        assert "Filler" not in result
        db.close()


    @pytest.mark.asyncio
    async def test_sessions_search_does_not_leak_other_users_sessions(self, tmp_path):
        """Search results honor the same owner-scoping guard as listing —
        a matching title owned by a different user/chat must not surface."""
        db = _storage_handle(tmp_path)
        event = _make_event(text="/resume search an94")
        lane_key = _session_key_for_event(event)
        seed_session(
            db, "mine", "telegram", session_key=lane_key,
            user_id="12345", chat_id="67890",
        )
        db.sessions.set_title("mine", "AN-94 mine")
        seed_session(
            db, "theirs", "telegram",
            session_key="agent:main:telegram:dm:55555",
            user_id="99999", chat_id="55555",
        )
        db.sessions.set_title("theirs", "AN-94 someone else's secret")

        runner = _make_runner(session_db=db, event=event)
        result = await runner._handle_resume_command(event)

        assert "AN-94 mine" in result
        assert "theirs" not in result
        assert "secret" not in result
        db.close()


    @pytest.mark.asyncio
    async def test_resume_persisted_fallback_fails_closed_on_user_id_alt(self, tmp_path):
        """egilewski/CodeRabbit probe: Signal/Feishu key the session participant
        on ``user_id_alt or user_id`` (build_session_key), but the sessions table
        stores only user_id. So a persisted per-user row that a caller shares the
        user_id of — but NOT the user_id_alt — maps to a DIFFERENT live session
        key; the persisted fallback must NOT match it on user_id alone (IDOR).

        The live-origin guard already compares user_id_alt correctly; here the
        target is persisted-only, so the fallback fails closed whenever the
        caller keys on user_id_alt and the row can't prove that participant."""
        db = _storage_handle(tmp_path)
        # Persisted rows carry only user_id (no user_id_alt column).
        seed_session(db, "victim_alt_group", "signal", user_id="+15550001111",
                         chat_id="signal-group", chat_type="group")
        seed_session(db, "victim_alt_dm", "signal", user_id="+15550001111")  # no chat_id
        runner = _make_runner(session_db=db)
        runner._gateway_session_origin_for_id = lambda sid: None  # persisted-only

        # Per-user group: attacker shares user_id but has a different user_id_alt
        # → different session key → must fail closed (was: allowed via user_id).
        attacker = SessionSource(platform=Platform.SIGNAL, chat_id="signal-group",
                                 chat_type="group", user_id="+15550001111",
                                 user_id_alt="attacker-uuid")
        assert await runner._resume_target_allowed(attacker, "victim_alt_group",
                                                   allow_override=False) is False
        # No-chat_id DM keyed purely on the participant: same block.
        dm_attacker = SessionSource(platform=Platform.SIGNAL, chat_id=None,
                                    chat_type="dm", user_id="+15550001111",
                                    user_id_alt="attacker-uuid")
        assert await runner._resume_target_allowed(dm_attacker, "victim_alt_dm",
                                                   allow_override=False) is False

        # Regression: a caller WITHOUT user_id_alt (Telegram-style, keyed on
        # user_id) still resumes its own persisted per-user group row.
        tg_db = _storage_handle(tmp_path / "tg")
        seed_session(tg_db, "own_group", "telegram", user_id="12345",
                            chat_id="chat-a", chat_type="group")
        tg_runner = _make_runner(session_db=tg_db)
        tg_runner._gateway_session_origin_for_id = lambda sid: None
        tg_caller = SessionSource(platform=Platform.TELEGRAM, chat_id="chat-a",
                                  chat_type="group", user_id="12345")
        assert await tg_runner._resume_target_allowed(tg_caller, "own_group",
                                                      allow_override=False) is True

        # Regression: an EXPLICITLY-shared group is unaffected — participant
        # scoping doesn't apply, so an alt-keyed co-member still resumes.
        runner.config.group_sessions_per_user = False
        assert await runner._resume_target_allowed(attacker, "victim_alt_group",
                                                   allow_override=False) is True
        db.close()
        tg_db.close()

    @pytest.mark.asyncio
    async def test_gateway_dispatches_resume_listing(self, tmp_path):
        db = _storage_handle(tmp_path)
        seed_session(db, "tg_session", "telegram", user_id="12345", chat_id="67890")
        db.sessions.set_title("tg_session", "Telegram Work")

        event = _make_event(text="/resume")
        runner = _make_runner(session_db=db, event=event)
        runner._handle_resume_command = AsyncMock(return_value="sessions output")

        result = await runner._handle_message(event)

        assert result == "sessions output"
        runner._handle_resume_command.assert_awaited_once_with(event)
        db.close()


class TestSameOriginChatGroupScoping:
    """Live group sessions are per-user by default (group_sessions_per_user=True),
    so a co-member must not be able to resume another member's live group session
    via the live-origin branch of _resume_target_allowed (IDOR)."""

    @staticmethod
    def _src(user_id, *, chat_type="group", chat_id="guild-123",
             platform=Platform.DISCORD, user_id_alt=None, thread_id=None):
        return SessionSource(platform=platform, chat_id=chat_id,
                             chat_type=chat_type, user_id=user_id,
                             user_id_alt=user_id_alt, thread_id=thread_id)


    def test_dm_cross_user_blocked_without_chat_id(self):
        # No-chat_id DM: build_session_key falls back to the participant id
        # (user_id_alt or user_id), so two different participants are different
        # origins and must not match. (With a chat_id present the DM key IS the
        # chat_id — see test_dm_same_chat_id_is_same_origin.)
        runner = _make_runner()
        a = self._src("alice", chat_type="dm", chat_id=None)
        b = self._src("bob", chat_type="dm", chat_id=None)
        assert runner._same_origin_chat(a, b) is False


    @pytest.mark.asyncio
    async def test_resume_target_allowed_blocks_cross_user_live_group(self):
        """End-to-end via the live-origin branch: Alice cannot resume Bob's
        active group session in the same chat."""
        runner = _make_runner()
        bob = self._src("bob")
        runner._gateway_session_origin_for_id = lambda sid: bob
        assert await runner._resume_target_allowed(
            self._src("alice"), "bobs_live_sid", allow_override=False
        ) is False

    # --- thread scoping: thread_id is part of the session key, so a session in
    # one thread must never match a caller in another thread of the same chat,
    # even when threads are shared among participants by default. ---


    def test_allows_same_thread_shared_participants(self):
        """Threads are shared by default (thread_sessions_per_user=False), so
        co-members in the SAME thread share the session."""
        runner = _make_runner()
        a = self._src("alice", thread_id="thread-A")
        b = self._src("bob", thread_id="thread-A")
        assert runner._same_origin_chat(a, b) is True


    def test_blocks_thread_vs_no_thread(self):
        """A threaded origin must not match a non-threaded caller in the same
        parent chat (and vice versa)."""
        runner = _make_runner()
        threaded = self._src("alice", thread_id="thread-A")
        parent = self._src("alice", thread_id=None)
        assert runner._same_origin_chat(parent, threaded) is False
        assert runner._same_origin_chat(threaded, parent) is False


class TestResumeRowVisibleMatrixAllScoping:
    """Non-admin Matrix `/resume --all` must NOT enumerate every Matrix titled
    session: the cross-room listing short-circuit is admin-only, mirroring the
    non-Matrix branch. A non-admin `--all` falls back to same-room scoping."""

    @staticmethod
    def _matrix_src(chat_id="!room-a:hs", user_id="@alice:hs"):
        return SessionSource(platform=Platform.MATRIX, chat_id=chat_id,
                             chat_type="group", user_id=user_id)

    @pytest.mark.asyncio
    async def test_non_admin_all_does_not_expose_other_room(self):
        runner = _make_runner()
        runner._resume_caller_is_admin = lambda src: False
        # Titled row whose live origin is a DIFFERENT Matrix room.
        other_room = SessionSource(platform=Platform.MATRIX, chat_id="!room-b:hs",
                                   chat_type="group", user_id="@bob:hs")
        runner._gateway_session_origin_for_id = lambda sid: other_room
        row = {"id": "sid_other_room"}
        assert await runner._resume_row_visible(self._matrix_src(), row, allow_all=True) is False


class TestSameMatrixRoomThreadScoping:
    """Matrix `/resume` (direct and listing) scopes by room AND thread: a live
    session in another thread of the same room is a different session
    (build_session_key appends thread_id), so a caller in thread A must not
    resume/enumerate a target whose origin is in thread B. Non-threaded rooms
    keep room-level sharing unchanged."""

    @staticmethod
    def _msrc(chat_id="!room-a:hs", user_id="@alice:hs", thread_id=None):
        return SessionSource(platform=Platform.MATRIX, chat_id=chat_id,
                             chat_type="group", user_id=user_id, thread_id=thread_id)

    @pytest.mark.parametrize("per_user", [True, False])
    def test_same_room_no_thread_follows_the_room_session_key(self, per_user):
        """A shared room key is one session for every member; a per-user key (the default) is not."""
        runner = _make_runner()
        runner.config = SimpleNamespace(group_sessions_per_user=per_user, thread_sessions_per_user=False)
        a = self._msrc(user_id="@alice:hs")
        b = self._msrc(user_id="@bob:hs")
        assert runner._same_origin_chat(a, b) is not per_user
        assert runner._same_origin_chat(a, a) is True


    def test_cross_thread_same_room_blocked(self):
        """The reviewer's probe: caller in thread-a, target origin in thread-b
        of the same room → must not match."""
        runner = _make_runner()
        caller = self._msrc(thread_id="thread-a")
        victim_origin = self._msrc(thread_id="thread-b")
        assert runner._same_origin_chat(caller, victim_origin) is False


class TestResumeCallerAdminAmbiguousScope:
    """Ambiguous chat_type + both scopes gated: a scope-specific admin must not pass the
    admin check end-to-end (cross-origin /resume and /goal gate add ride this)."""

    def _runner_with_both_scopes_gated(self):
        from gateway.config import PlatformConfig
        runner = _make_runner()
        runner.config = SimpleNamespace(platforms={
            Platform.TELEGRAM: PlatformConfig(enabled=True, extra={
                "allow_admin_from": ["dm-admin", "dual-admin"],
                "group_allow_admin_from": ["group-admin", "dual-admin"],
            }),
        })
        return runner

    def test_ambiguous_source_group_only_admin_is_not_admin(self):
        runner = self._runner_with_both_scopes_gated()
        src = SessionSource(platform=Platform.TELEGRAM, chat_id="dm-chat",
                            chat_type=None, user_id="group-admin")
        assert runner._resume_caller_is_admin(src) is False

    def test_ambiguous_source_dm_only_admin_is_not_admin(self):
        runner = self._runner_with_both_scopes_gated()
        src = SessionSource(platform=Platform.TELEGRAM, chat_id="dm-chat",
                            chat_type=None, user_id="dm-admin")
        assert runner._resume_caller_is_admin(src) is False

    def test_ambiguous_source_dual_scope_admin_stays_admin(self):
        runner = self._runner_with_both_scopes_gated()
        src = SessionSource(platform=Platform.TELEGRAM, chat_id="dm-chat",
                            chat_type=None, user_id="dual-admin")
        assert runner._resume_caller_is_admin(src) is True


class TestBlankChatTypeOwnershipProof:
    """A blank chat_type could be a group: the /resume ownership proofs must not read it as a DM,
    or a member in group chat -100 could take over another member's per-user session there."""

    @staticmethod
    def _src(user_id, chat_type):
        return SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type=chat_type,
                             user_id=user_id)

    @pytest.mark.parametrize("chat_type", ["", "  ", None])
    def test_blank_caller_cannot_match_other_members_group_origin(self, chat_type):
        runner = _make_runner()
        victim = self._src("victim", "group")
        assert runner._same_origin_chat(self._src("mallory", chat_type), victim) is False
        assert runner._same_origin_chat(self._src("victim", chat_type), victim) is True

    @pytest.mark.parametrize("chat_type", ["", "  ", None])
    def test_blank_caller_cannot_prove_other_members_group_row(self, chat_type):
        runner = _make_runner()
        row = {"source": "telegram", "chat_id": "-100", "chat_type": "group", "user_id": "victim"}
        assert runner._persisted_row_proves_owner(self._src("mallory", chat_type), row) is False
        assert runner._persisted_row_proves_owner(self._src("victim", chat_type), row) is True


class TestResumePersistedAltMigration:
    """Feishu tenant user_id upgrade: rows created while the app only saw the open_id stored
    ``user_id=ou_...``; the caller now keys on the tenant user_id with the union_id alt. The
    persisted fallback must accept a row whose own ``origin_json.user_id_alt`` matches the
    caller's alt (the row's stored identity, no migration needed), and still fail closed for
    an attacker who shares the chat and user_id but has a different alt."""

    _FEISHU_DM_ORIGIN = json.dumps({
        "platform": "feishu", "chat_id": "oc_dm1", "chat_type": "dm",
        "user_id": "ou_old_openid", "user_id_alt": "on_owner_union"})

    @staticmethod
    def _feishu_dm(user_id="55133", user_id_alt="on_owner_union"):
        return SessionSource(platform=Platform.FEISHU, chat_id="oc_dm1", chat_type="dm",
                             user_id=user_id, user_id_alt=user_id_alt)

    @pytest.mark.asyncio
    async def test_owner_resumes_row_created_under_old_open_id(self, tmp_path):
        db = _storage_handle(tmp_path)
        seed_session(db, "own_dm", "feishu", user_id="ou_old_openid", chat_id="oc_dm1",
                     chat_type="dm", origin_json=self._FEISHU_DM_ORIGIN)
        runner = _make_runner(session_db=db)
        runner._gateway_session_origin_for_id = lambda sid: None  # persisted-only
        assert await runner._resume_target_allowed(self._feishu_dm(), "own_dm",
                                                   allow_override=False) is True
        db.close()

    @pytest.mark.asyncio
    async def test_attacker_sharing_chat_and_user_id_but_not_alt_blocked(self, tmp_path):
        db = _storage_handle(tmp_path)
        seed_session(db, "victim_dm", "feishu", user_id="ou_old_openid", chat_id="oc_dm1",
                     chat_type="dm", origin_json=self._FEISHU_DM_ORIGIN)
        runner = _make_runner(session_db=db)
        runner._gateway_session_origin_for_id = lambda sid: None
        attacker = self._feishu_dm(user_id_alt="on_attacker_union")
        assert await runner._resume_target_allowed(attacker, "victim_dm",
                                                   allow_override=False) is False
        db.close()

    @pytest.mark.asyncio
    async def test_row_without_origin_alt_still_fails_closed(self, tmp_path):
        db = _storage_handle(tmp_path)
        seed_session(db, "no_origin", "feishu", user_id="ou_old_openid", chat_id="oc_dm1",
                     chat_type="dm")
        runner = _make_runner(session_db=db)
        runner._gateway_session_origin_for_id = lambda sid: None
        assert await runner._resume_target_allowed(self._feishu_dm(), "no_origin",
                                                   allow_override=False) is False
        db.close()

    @pytest.mark.asyncio
    async def test_per_user_group_row_proved_by_origin_alt(self, tmp_path):
        origin = json.dumps({
            "platform": "feishu", "chat_id": "oc_group1", "chat_type": "group",
            "user_id": "ou_old_openid", "user_id_alt": "on_owner_union"})
        db = _storage_handle(tmp_path)
        seed_session(db, "own_group", "feishu", user_id="ou_old_openid", chat_id="oc_group1",
                     chat_type="group", origin_json=origin)
        runner = _make_runner(session_db=db)
        runner._gateway_session_origin_for_id = lambda sid: None
        caller = SessionSource(platform=Platform.FEISHU, chat_id="oc_group1", chat_type="group",
                               user_id="55133", user_id_alt="on_owner_union")
        assert await runner._resume_target_allowed(caller, "own_group",
                                                   allow_override=False) is True
        # A different alt keeps the per-user row protected.
        attacker = SessionSource(platform=Platform.FEISHU, chat_id="oc_group1", chat_type="group",
                                 user_id="55133", user_id_alt="on_attacker_union")
        assert await runner._resume_target_allowed(attacker, "own_group",
                                                   allow_override=False) is False
        db.close()
