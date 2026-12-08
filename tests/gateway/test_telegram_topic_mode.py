"""Tests for Telegram private-chat topic-mode routing.

Topic mode makes the root Telegram DM a system lobby while user-created
Telegram topics act as independent Hermes session lanes.
"""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.context_compressor import (
    HISTORICAL_TASK_HEADING,
    SUMMARY_PREFIX,
    _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
)
from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionEntry, SessionSource, build_session_key
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _make_source(*, thread_id: str | None = None) -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="208214988",
        chat_id="208214988",
        user_name="tester",
        chat_type="dm",
        thread_id=thread_id,
    )


def _make_event(text: str, *, thread_id: str | None = None) -> MessageEvent:
    return MessageEvent(
        text=text,
        source=_make_source(thread_id=thread_id),
        message_id="m1",
    )


def _make_group_source(*, thread_id: str | None = None) -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="208214988",
        chat_id="-100123",
        user_name="tester",
        chat_type="group",
        thread_id=thread_id,
    )


def _make_group_event(text: str, *, thread_id: str | None = None) -> MessageEvent:
    return MessageEvent(
        text=text,
        source=_make_group_source(thread_id=thread_id),
        message_id="gm1",
    )


def _make_runner(session_db=None):
    from gateway.run import GatewayRunner

    class _Runner(GatewayRunner):
        persistence = None  # the storage interface handle ``session_db``, set below

    runner = object.__new__(_Runner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")}
    )
    adapter = MagicMock()
    adapter.config = runner.config.platforms[Platform.TELEGRAM]  # the receiving bot's own extra
    adapter.send = AsyncMock()
    adapter.send_image_file = AsyncMock()
    adapter._bot = None
    adapter._create_dm_topic = AsyncMock(return_value=None)
    adapter.rename_dm_topic = AsyncMock()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(
        emit=AsyncMock(),
        emit_collect=AsyncMock(return_value=[]),
        loaded_hooks=False,
    )

    runner.session_store = MagicMock()
    runner.session_store._generate_session_key.side_effect = lambda source: build_session_key(
        source,
        group_sessions_per_user=getattr(runner.config, "group_sessions_per_user", True),
        thread_sessions_per_user=getattr(runner.config, "thread_sessions_per_user", False),
    )
    runner.session_store.get_or_create_session.side_effect = lambda source, force_new=False, **_kwargs: SessionEntry(
        session_key=build_session_key(
            source,
            group_sessions_per_user=getattr(runner.config, "group_sessions_per_user", True),
            thread_sessions_per_user=getattr(runner.config, "thread_sessions_per_user", False),
        ),
        session_id="sess-topic" if source.thread_id else "sess-root",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
        origin=source,
    )
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner.session_store.append_to_transcript = MagicMock()
    runner.session_store.rewrite_transcript = MagicMock()
    runner.session_store.update_session = MagicMock()
    runner.session_store.reset_session = MagicMock(return_value=None)

    # Default switch_session impl: returns a SessionEntry carrying the target
    # session_id. Mirrors SessionStore.switch_session semantics for tests that
    # exercise Telegram topic binding rebinds without a real store.
    def _switch_session(session_key, target_session_id, *, expected_session_id=None, preserve_prompt_pin=True):
        return SessionEntry(
            session_key=session_key,
            session_id=target_session_id,
            created_at=datetime.now(),
            updated_at=datetime.now(),
            platform=Platform.TELEGRAM,
            chat_type="dm",
            origin=None,
        )
    runner.session_store.switch_session = MagicMock(side_effect=_switch_session)
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._session_model_overrides = {}
    runner._pending_model_notes = {}
    # The gateway reads the storage interface handle as ``persistence`` and as its pinned ``_session_db``.
    runner.persistence = runner._session_db = session_db
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._show_reasoning = False
    runner._draining = False
    runner._busy_input_mode = "interrupt"
    runner._is_user_authorized = lambda _source: True
    runner._session_key_for_source = lambda source: build_session_key(
        source,
        group_sessions_per_user=getattr(runner.config, "group_sessions_per_user", True),
        thread_sessions_per_user=getattr(runner.config, "thread_sessions_per_user", False),
    )
    runner._set_session_env = lambda _context: None
    runner._should_send_voice_reply = lambda *_args, **_kwargs: False
    runner._send_voice_reply = AsyncMock()
    runner._emit_gateway_run_progress = AsyncMock()
    runner._invalidate_session_run_generation = MagicMock()
    runner._begin_session_run_generation = MagicMock(return_value=1)
    runner._is_session_run_current = MagicMock(return_value=True)
    # Bypass the destructive-slash confirm gate — these tests focus on
    # /new topic-mode mechanics, not the confirm prompt itself.
    runner._read_user_config = lambda: {
        "approvals": {"destructive_slash_confirm": False}
    }
    runner._release_running_agent_state = MagicMock()
    runner._evict_cached_agent = MagicMock()
    runner._clear_session_boundary_security_state = MagicMock()
    runner._set_session_reasoning_override = MagicMock()
    runner._format_session_info = MagicMock(return_value="")
    return runner


@pytest.mark.asyncio
async def test_root_dm_auto_transfer_creates_a_new_topic_when_opted_in(tmp_path):
    """Regression for #139136: opt-in root-DM messages start a fresh topic lane."""
    db = storage_handle(tmp_path)
    _seed_two_topic_bindings(db)
    runner = _make_runner(session_db=db)
    runner.config.platforms[Platform.TELEGRAM].extra["dm_topic_auto_transfer"] = True
    runner.adapters[Platform.TELEGRAM]._create_dm_topic.return_value = 777

    assert await runner._transfer_telegram_root_dm(_make_source()) == ("777", True)
    runner.adapters[Platform.TELEGRAM]._create_dm_topic.assert_awaited_once()


@pytest.mark.asyncio
async def test_root_dm_auto_transfer_failure_keeps_lobby_recovery(tmp_path):
    db = storage_handle(tmp_path)
    _seed_two_topic_bindings(db)
    runner = _make_runner(session_db=db)
    runner.config.platforms[Platform.TELEGRAM].extra["dm_topic_auto_transfer"] = True
    runner.adapters[Platform.TELEGRAM]._create_dm_topic.return_value = None

    assert await runner._transfer_telegram_root_dm(_make_source()) == ("222", False)
    runner.adapters[Platform.TELEGRAM]._create_dm_topic.assert_awaited_once()


@pytest.mark.asyncio
async def test_root_dm_auto_transfer_is_off_by_default(tmp_path):
    db = storage_handle(tmp_path)
    _seed_two_topic_bindings(db)
    runner = _make_runner(session_db=db)

    source = _make_source()
    assert await runner._transfer_telegram_root_dm(source) is None
    assert runner._recover_telegram_topic_thread_id(source) == "222"
    runner.adapters[Platform.TELEGRAM]._create_dm_topic.assert_not_awaited()


def test_root_dm_auto_transfer_defers_lobby_recovery_until_creation_attempt(tmp_path):
    db = storage_handle(tmp_path)
    _seed_two_topic_bindings(db)
    runner = _make_runner(session_db=db)
    runner.config.platforms[Platform.TELEGRAM].extra["dm_topic_auto_transfer"] = True

    source = _make_source()
    assert runner._recover_telegram_topic_thread_id(source) is None
    assert runner._recover_telegram_lobby_thread_id(source) == "222"


@pytest.mark.asyncio
async def test_topic_restore_quote_never_exposes_compaction_scaffolding(tmp_path):
    db = storage_handle(tmp_path)
    db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(
        db, "restorable", "telegram",
        user_id="208214988",
    )
    db.sessions.set_title("restorable", "Browser control")
    seed_messages(db, "restorable", {"role": "assistant", "content": "real completed answer"})
    summary = (
        f"{SUMMARY_PREFIX}\n\n"
        f"{HISTORICAL_TASK_HEADING}\nold work\n\n"
        f"{_SUMMARY_END_MARKER}"
    )
    seed_messages(db, "restorable", {"role": "assistant", "content": summary})
    runner = _make_runner(session_db=db)

    result = await runner._restore_telegram_topic_session(
        _make_event("/topic restorable", thread_id="17585"),
        "restorable",
    )

    assert "Last Hermes message:\nreal completed answer" in result
    assert "CONTEXT COMPACTION" not in result
    assert "Historical Task Snapshot" not in result


@pytest.mark.asyncio
async def test_topic_restore_quote_unwraps_merged_assistant_carrier(tmp_path):
    db = storage_handle(tmp_path)
    db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(
        db, "restorable", "telegram",
        user_id="208214988",
    )
    carrier = (
        f"{_MERGED_PRIOR_CONTEXT_HEADER}\n"
        "real completed answer\n\n"
        f"{_MERGED_SUMMARY_DELIMITER}\n\n"
        f"{SUMMARY_PREFIX}\n\n"
        f"{HISTORICAL_TASK_HEADING}\nold work\n\n"
        f"{_SUMMARY_END_MARKER}"
    )
    seed_messages(db, "restorable", {"role": "assistant", "content": carrier})
    runner = _make_runner(session_db=db)

    result = await runner._restore_telegram_topic_session(
        _make_event("/topic restorable", thread_id="17585"),
        "restorable",
    )

    assert "Last Hermes message:\nreal completed answer" in result
    assert "PRIOR CONTEXT" not in result
    assert "CONTEXT COMPACTION" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("thread_id", [None, "1"])
async def test_internal_root_telegram_dm_event_bypasses_topic_lobby(
    monkeypatch, thread_id
):
    import gateway.run as gateway_run

    runner = _make_runner()
    runner._telegram_topic_mode_enabled = lambda source: True
    runner._handle_message_with_agent = AsyncMock(return_value="agent response")

    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    event = MessageEvent(
        text="[SYSTEM: kanban task completed]",
        source=_make_source(thread_id=thread_id),
        message_id="wake-1",
        internal=True,
    )
    result = await runner._handle_message(event)

    assert result == "agent response"
    assert runner._handle_message_with_agent.await_count == 1
    assert runner._handle_message_with_agent.await_args.args[0] is event


@pytest.mark.asyncio
async def test_root_telegram_dm_new_shows_create_topic_instruction(monkeypatch):
    import gateway.run as gateway_run

    runner = _make_runner()
    runner._telegram_topic_mode_enabled = lambda source: True
    runner._run_agent = AsyncMock(
        side_effect=AssertionError("/new in root Telegram DM must not start an agent")
    )

    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    result = await runner._handle_message(_make_event("/new"))

    assert result
    runner._run_agent.assert_not_called()
    runner.session_store.reset_session.assert_not_called()
    runner.session_store.get_or_create_session.assert_not_called()


@pytest.mark.asyncio
async def test_managed_topic_binding_reuses_restored_session_over_static_lane_session(
    tmp_path, monkeypatch
):
    import gateway.run as gateway_run

    session_db = storage_handle(tmp_path)
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(
        session_db, "restored-session", "telegram",
        user_id="208214988",
    )
    session_db.routing.bind_topic(
        chat_id="208214988",
        thread_id="17585",
        user_id="208214988",
        session_key=build_session_key(_make_source(thread_id="17585")),
        session_id="restored-session",
        managed_mode="restored",
    )
    runner = _make_runner(session_db=session_db)
    captured = {}

    async def fake_run_agent(*args, **kwargs):
        captured["session_id"] = kwargs.get("session_id")
        return {
            "success": True,
            "final_response": "restored response",
            "session_id": kwargs.get("session_id"),
            "messages": [],
        }

    runner._run_agent = AsyncMock(side_effect=fake_run_agent)

    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    result = await runner._handle_message(_make_event("continue restored", thread_id="17585"))

    assert result == "restored response"
    assert captured["session_id"] == "restored-session"


@pytest.mark.asyncio
async def test_telegram_group_prompt_is_not_topic_lobby_even_when_dm_topic_mode_enabled(
    tmp_path, monkeypatch
):
    import gateway.run as gateway_run

    session_db = storage_handle(tmp_path)
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    runner = _make_runner(session_db=session_db)
    runner._handle_message_with_agent = AsyncMock(return_value="group agent response")

    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    result = await runner._handle_message(_make_group_event("hello group", thread_id="555"))

    assert result == "group agent response"
    runner._handle_message_with_agent.assert_awaited_once()
    assert session_db.routing.get_topic_binding(chat_id="-100123", thread_id="555") is None


@pytest.mark.asyncio
async def test_group_new_keeps_existing_reset_semantics_when_dm_topic_mode_enabled(
    tmp_path, monkeypatch
):
    import gateway.run as gateway_run

    session_db = storage_handle(tmp_path)
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    runner = _make_runner(session_db=session_db)
    group_source = _make_group_source(thread_id="555")
    group_key = build_session_key(group_source)
    new_entry = SessionEntry(
        session_key=group_key,
        session_id="new-group-session",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="group",
        origin=group_source,
    )
    runner.session_store.reset_session.return_value = new_entry

    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )
    # /new appends a random tip from hermes_cli.tips; one tip's text contains
    # the phrase "parallel work", which collides with the negative assertion
    # below (observed as a 1-in-N CI flake). Pin the tip.
    monkeypatch.setattr(
        "hermes_cli.tips.get_random_tip", lambda: "pinned tip for test"
    )

    result = await runner._handle_message(_make_group_event("/new", thread_id="555"))

    assert "Started a new Hermes session in this topic" not in result
    assert "parallel work" not in result
    runner.session_store.reset_session.assert_called_once_with(group_key)


@pytest.mark.asyncio
async def test_new_inside_telegram_topic_rewrites_binding_to_new_session(tmp_path, monkeypatch):
    """Regression: /new inside a topic must rewrite the binding table.

    Previously /new reset the SessionStore entry but the
    telegram_dm_topic_bindings row still pointed at the old session_id;
    the next inbound message would look up the stale binding and switch
    back to the old session, making /new a no-op.
    """
    import gateway.run as gateway_run

    session_db = storage_handle(tmp_path)
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(
        session_db, "old-topic-session", "telegram",
        user_id="208214988",
    )
    topic_source = _make_source(thread_id="17585")
    topic_key = build_session_key(topic_source)
    session_db.routing.bind_topic(
        chat_id="208214988",
        thread_id="17585",
        user_id="208214988",
        session_key=topic_key,
        session_id="old-topic-session",
    )

    runner = _make_runner(session_db=session_db)
    new_entry = SessionEntry(
        session_key=topic_key,
        session_id="new-topic-session",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
        origin=topic_source,
    )
    # Mirror SessionStore.reset_session: in production it calls
    # a session row for the new id before returning, so the
    # bindings FK can reference it.
    seed_session(
        session_db, "new-topic-session", "telegram",
        user_id="208214988",
    )
    runner.session_store.reset_session.return_value = new_entry
    runner._agent_cache_lock = None

    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    await runner._handle_message(_make_event("/new", thread_id="17585"))

    binding = session_db.routing.get_topic_binding(
        chat_id="208214988", thread_id="17585",
    )
    assert binding is not None
    assert binding.session_id == "new-topic-session"


@pytest.mark.asyncio
async def test_topic_binding_follows_compression_tip_on_read(tmp_path, monkeypatch):
    """Stale topic bindings auto-heal to the compression child on next inbound.

    Regression for #20470 / #29712 / #33414. After compression rotates the
    session_id, the binding row still pointed at the parent. On the next
    inbound message in that topic, the gateway used to reload the oversized
    parent transcript and re-run preflight compression — sometimes in a loop.
    The read path now walks the compression lineage to its tip and rewrites
    the binding to the descendant.
    """
    import gateway.run as gateway_run

    session_db = storage_handle(tmp_path)
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    # Build a parent -> compression child chain. Ending a session sets ended_at;
    # creating one sets started_at to "now", so the child's started_at is
    # always >= parent's ended_at on a real clock.
    seed_session(
        session_db, "parent-session", "telegram", user_id="208214988",
    )
    session_db.sessions.end("parent-session", "compression")
    seed_session(
        session_db, "child-session", "telegram",
        user_id="208214988",
        parent_session_id="parent-session",
    )
    topic_source = _make_source(thread_id="17585")
    topic_key = build_session_key(topic_source)
    # Pre-bug binding: topic still pointed at the pre-compression parent.
    session_db.routing.bind_topic(
        chat_id="208214988",
        thread_id="17585",
        user_id="208214988",
        session_key=topic_key,
        session_id="parent-session",
    )

    runner = _make_runner(session_db=session_db)
    # switch_session() returns a SessionEntry pointing at whatever id was
    # requested; capture the requested id for assertion.
    switched_to: dict = {}

    def fake_switch(_key, new_session_id, *, expected_session_id=None):
        switched_to["id"] = new_session_id
        return SessionEntry(
            session_key=topic_key,
            session_id=new_session_id,
            created_at=datetime.now(),
            updated_at=datetime.now(),
            platform=Platform.TELEGRAM,
            chat_type="dm",
            origin=topic_source,
        )

    runner.session_store.switch_session = MagicMock(side_effect=fake_switch)
    # The route names whatever the switch set (the binding write checks it still does).
    runner.session_store.peek_session_id = MagicMock(side_effect=lambda _key: switched_to.get("id", "parent-session"))
    runner._run_agent = AsyncMock(
        return_value={
            "success": True,
            "final_response": "ok",
            "session_id": "child-session",
            "messages": [],
        }
    )

    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    await runner._handle_message(_make_event("follow up after compression", thread_id="17585"))

    # The route was advanced to the compression tip, not the stale parent.
    assert switched_to.get("id") == "child-session"
    # The binding row was rewritten to point at the descendant so future
    # inbound messages skip the tip walk and resolve directly.
    refreshed = session_db.routing.get_topic_binding(
        chat_id="208214988", thread_id="17585",
    )
    assert refreshed is not None
    assert refreshed.session_id == "child-session"


@pytest.mark.asyncio
async def test_topic_binding_heal_switches_with_cas_on_snapshot_session(tmp_path):
    """The topic-binding heal repoints the route as a compare-and-swap on the session it resolved.

    ``_hmwa_heal_telegram_topic_binding`` awaits two DB lookups between reading the route and
    calling ``switch_session``; a /new or /resume that lands in that window must win, so the
    switch is pinned to the snapshot ``session_entry.session_id`` via ``expected_session_id=``.
    """
    session_db = storage_handle(tmp_path)
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(session_db, "bound-session", "telegram", user_id="208214988")
    topic_source = _make_source(thread_id="17585")
    topic_key = build_session_key(topic_source)
    session_db.routing.bind_topic(
        chat_id="208214988", thread_id="17585", user_id="208214988",
        session_key=topic_key, session_id="bound-session",
    )
    runner = _make_runner(session_db=session_db)
    snapshot = runner.session_store.get_or_create_session(topic_source)
    assert snapshot.session_id != "bound-session"

    await runner._hmwa_heal_telegram_topic_binding(topic_source, snapshot, topic_key)

    runner.session_store.switch_session.assert_called_once_with(
        topic_key, "bound-session", expected_session_id=snapshot.session_id,
    )


@pytest.mark.asyncio
async def test_topic_binding_heal_drops_binding_whose_target_row_is_gone(tmp_path, caplog):
    """A binding naming a session id with no ``sessions`` row is stale, not a resume target.

    Regression for #139283. The heal used to switch the route onto the rowless id
    unconditionally; the next peer refresh then re-created that row and the topic silently
    re-adopted its old transcript. It must instead stay on the current session, rebind, and
    leave a WARNING breadcrumb.
    """
    import logging
    import sqlite3

    session_db = storage_handle(tmp_path)
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(session_db, "dead-session", "telegram", user_id="208214988")
    topic_source = _make_source(thread_id="17585")
    topic_key = build_session_key(topic_source)
    session_db.routing.bind_topic(
        chat_id="208214988", thread_id="17585", user_id="208214988",
        session_key=topic_key, session_id="dead-session",
    )
    # Production precondition from #139283: the sessions row was removed by a connection
    # running with foreign_keys OFF, so the binding's ON DELETE CASCADE never fired.
    conn = sqlite3.connect(tmp_path / "state.db")
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("DELETE FROM sessions WHERE id = 'dead-session'")
    conn.commit()
    conn.close()

    runner = _make_runner(session_db=session_db)
    snapshot = runner.session_store.get_or_create_session(topic_source)
    assert snapshot.session_id != "dead-session"
    # The current session's row exists in production (the route lives on it) — mirror that
    # so the rebind below satisfies the binding's foreign key.
    seed_session(session_db, snapshot.session_id, "telegram", user_id="208214988")

    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        healed = await runner._hmwa_heal_telegram_topic_binding(topic_source, snapshot, topic_key)

    runner.session_store.switch_session.assert_not_called()
    assert healed is snapshot
    refreshed = session_db.routing.get_topic_binding(chat_id="208214988", thread_id="17585")
    assert refreshed is not None
    assert refreshed.session_id == snapshot.session_id
    assert "no sessions row" in caplog.text


@pytest.mark.asyncio
async def test_rowless_binding_repair_does_not_undo_concurrent_new(tmp_path, monkeypatch):
    """A /new that rebinds the topic while the heal awaits the rowless-target lookup wins:
    the repair only replaces a binding still naming the stale id."""
    import sqlite3

    session_db = storage_handle(tmp_path)
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(session_db, "dead-session", "telegram", user_id="208214988")
    topic_source = _make_source(thread_id="17585")
    topic_key = build_session_key(topic_source)
    session_db.routing.bind_topic(
        chat_id="208214988", thread_id="17585", user_id="208214988",
        session_key=topic_key, session_id="dead-session",
    )
    conn = sqlite3.connect(tmp_path / "state.db")
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("DELETE FROM sessions WHERE id = 'dead-session'")
    conn.commit()
    conn.close()

    runner = _make_runner(session_db=session_db)
    snapshot = runner.session_store.get_or_create_session(topic_source)
    seed_session(session_db, snapshot.session_id, "telegram", user_id="208214988")
    seed_session(session_db, "fresh-after-new", "telegram", user_id="208214988")
    real_get_session = session_db.sessions.get

    def _get_session_racing_new(session_id):
        # /new lands during the lookup and rebinds the topic to its fresh session.
        session_db.routing.bind_topic(
            chat_id="208214988", thread_id="17585", user_id="208214988",
            session_key=topic_key, session_id="fresh-after-new",
        )
        return real_get_session(session_id)

    monkeypatch.setattr(session_db.sessions, "get", _get_session_racing_new)
    await runner._hmwa_heal_telegram_topic_binding(topic_source, snapshot, topic_key)

    refreshed = session_db.routing.get_topic_binding(chat_id="208214988", thread_id="17585")
    assert refreshed.session_id == "fresh-after-new"


@pytest.mark.asyncio
async def test_rowless_binding_repair_does_not_recreate_a_binding_cleared_mid_lookup(tmp_path, monkeypatch):
    """A /topic off that clears the chat's bindings while the heal awaits the rowless-target
    lookup wins too: the CAS refuses a missing row instead of inserting a fresh binding."""
    import sqlite3

    session_db = storage_handle(tmp_path)
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(session_db, "dead-session", "telegram", user_id="208214988")
    topic_source = _make_source(thread_id="17585")
    topic_key = build_session_key(topic_source)
    session_db.routing.bind_topic(
        chat_id="208214988", thread_id="17585", user_id="208214988",
        session_key=topic_key, session_id="dead-session",
    )
    conn = sqlite3.connect(tmp_path / "state.db")
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("DELETE FROM sessions WHERE id = 'dead-session'")
    conn.commit()
    conn.close()

    runner = _make_runner(session_db=session_db)
    snapshot = runner.session_store.get_or_create_session(topic_source)
    seed_session(session_db, snapshot.session_id, "telegram", user_id="208214988")
    real_get_session = session_db.sessions.get

    def _get_session_racing_topic_off(session_id):
        session_db.routing.disable_topic_mode(chat_id="208214988")
        return real_get_session(session_id)

    monkeypatch.setattr(session_db.sessions, "get", _get_session_racing_topic_off)
    await runner._hmwa_heal_telegram_topic_binding(topic_source, snapshot, topic_key)

    assert session_db.routing.get_topic_binding(chat_id="208214988", thread_id="17585") is None
    assert session_db.routing.bind_topic(
        chat_id="208214988", thread_id="17585", user_id="208214988", session_key=topic_key,
        session_id=snapshot.session_id, expected_session_id="dead-session",
    ) is False


@pytest.mark.asyncio
async def test_topic_root_command_lists_unlinked_sessions_for_restore(tmp_path, monkeypatch):
    import gateway.run as gateway_run

    session_db = storage_handle(tmp_path)
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(
        session_db, "old-unlinked", "telegram",
        user_id="208214988",
    )
    session_db.sessions.set_title("old-unlinked", "Old research")
    seed_messages(session_db, "old-unlinked", {"role": "user", "content": "first prompt"})
    seed_messages(session_db, "old-unlinked", {"role": "assistant", "content": "old answer"})
    seed_session(
        session_db, "already-linked", "telegram",
        user_id="208214988",
    )
    session_db.sessions.set_title("already-linked", "Already linked")
    session_db.routing.bind_topic(
        chat_id="208214988",
        thread_id="11111",
        user_id="208214988",
        session_key="agent:main:telegram:dm:208214988:11111",
        session_id="already-linked",
    )
    seed_session(
        session_db, "other-user", "telegram",
        user_id="someone-else",
    )
    runner = _make_runner(session_db=session_db)
    runner._run_agent = AsyncMock(
        side_effect=AssertionError("root /topic status must not enter the agent loop")
    )

    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    result = await runner._handle_message(_make_event("/topic"))

    assert "Old research" in result
    assert "old-unlinked" in result
    assert "Already linked" not in result
    assert "other-user" not in result
    runner._run_agent.assert_not_called()


@pytest.mark.asyncio
async def test_topic_restore_renames_topic_to_restored_session_title(
    tmp_path, monkeypatch
):
    import gateway.run as gateway_run

    session_db = storage_handle(tmp_path)
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(session_db, "old-session", "telegram", user_id="208214988")
    session_db.sessions.set_title("old-session", "Quarterly Tax Planning")
    seed_messages(session_db, "old-session", {"role": "user", "content": "help with taxes"},
                  {"role": "assistant", "content": "Sure, happy to help."})
    runner = _make_runner(session_db=session_db)
    runner._run_agent = AsyncMock(
        side_effect=AssertionError("/topic restore must not enter the agent loop")
    )

    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    result = await runner._handle_message(
        _make_event("/topic old-session", thread_id="17585")
    )

    # The restored topic must be renamed to the session title rather than
    # keeping Telegram's default (the raw "/topic <id>" command text).
    assert "Session restored: Quarterly Tax Planning" in result
    runner.adapters[Platform.TELEGRAM].rename_dm_topic.assert_awaited_once_with(
        chat_id="208214988",
        thread_id="17585",
        name="Quarterly Tax Planning",
        icon_custom_emoji_id=None,
    )
    runner._run_agent.assert_not_called()


@pytest.mark.asyncio
async def test_first_message_inside_topic_records_topic_binding(tmp_path, monkeypatch):
    import gateway.run as gateway_run

    session_db = storage_handle(tmp_path)
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(
        session_db, "sess-topic", "telegram",
        user_id="208214988",
    )
    runner = _make_runner(session_db=session_db)
    runner._handle_message_with_agent = AsyncMock(return_value="agent response")

    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    source = _make_source(thread_id="17585")
    entry = runner.session_store.get_or_create_session(source)
    runner._record_telegram_topic_binding(source, entry)

    binding = session_db.routing.get_topic_binding(
        chat_id="208214988",
        thread_id="17585",
    )
    assert binding is not None
    assert binding.user_id == "208214988"
    assert binding.session_id == "sess-topic"
    assert binding.session_key == build_session_key(_make_source(thread_id="17585"))


@pytest.mark.asyncio
async def test_handoff_to_telegram_dm_topic_uses_dm_lane_not_generic_thread(tmp_path):
    """Handoff-created Telegram DM topics must use the real DM-topic lane.

    A positive Telegram chat_id is a private chat. If handoff treats the new
    topic as generic chat_type="thread" with user_id="system:handoff", the
    synthetic turn lands under agent:...:thread:chat:topic while real user
    replies arrive as chat_type="dm" with user_id=chat_id. Recovery then sees
    the topic as unbound and can rewrite it to another recent topic.
    """
    session_db = storage_handle(tmp_path)
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    runner = _make_runner(session_db=session_db)
    runner.config.platforms[Platform.TELEGRAM].home_channel = HomeChannel(
        platform=Platform.TELEGRAM,
        chat_id="208214988",
        name="Tester DM",
    )
    adapter = runner.adapters[Platform.TELEGRAM]
    adapter.create_handoff_thread = AsyncMock(return_value="17585")
    adapter.send.return_value = SimpleNamespace(success=True)
    captured = {}

    async def fake_handle_message(event):
        captured["source"] = event.source
        return "handoff ok"

    runner._handle_message = AsyncMock(side_effect=fake_handle_message)
    runner.session_store.peek_session_id.return_value = "cli-session"  # the route the handoff switched

    await runner._process_handoff({
        "id": "cli-session",
        "title": "CLI work",
        "handoff_platform": "telegram",
    })

    expected_source = _make_source(thread_id="17585")
    expected_key = build_session_key(expected_source)
    runner.session_store.switch_session.assert_called_once_with(
        expected_key, "cli-session", preserve_prompt_pin=False,
    )
    assert captured["source"].chat_type == "dm"
    assert captured["source"].user_id == "208214988"
    assert captured["source"].thread_id == "17585"


@pytest.mark.asyncio
async def test_handoff_into_bound_dm_topic_rebinds_the_topic(tmp_path):
    """A handoff into an already-bound DM topic moves the topic binding to the handed-off session;
    else the next message's binding heal switches the topic straight back to its old session."""
    session_db = storage_handle(tmp_path)
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    topic_key = build_session_key(_make_source(thread_id="42"))
    seed_session(session_db, "old-topic-session", "telegram", user_id="208214988")
    seed_session(session_db, "cli-session", "cli")
    session_db.routing.bind_topic(chat_id="208214988", thread_id="42", user_id="208214988",
                                  session_key=topic_key, session_id="old-topic-session")
    runner = _make_runner(session_db=session_db)
    runner.config.platforms[Platform.TELEGRAM].home_channel = HomeChannel(
        platform=Platform.TELEGRAM, chat_id="208214988", name="Tester DM", thread_id="42")
    adapter = runner.adapters[Platform.TELEGRAM]
    adapter.create_handoff_thread = AsyncMock(return_value=None)
    adapter.send.return_value = SimpleNamespace(success=True)
    runner.session_store.switch_session.side_effect = lambda key, sid, **_kw: SessionEntry(
        session_key=key, session_id=sid, created_at=datetime.now(), updated_at=datetime.now(),
        platform=Platform.TELEGRAM, chat_type="dm")
    runner.session_store.peek_session_id.return_value = "cli-session"  # the route the handoff switched
    runner._handle_message = AsyncMock(return_value="handoff ok")

    await runner._process_handoff({"id": "cli-session", "title": "CLI work", "handoff_platform": "telegram"})

    binding = session_db.routing.get_topic_binding(chat_id="208214988", thread_id="42")
    assert binding.session_id == "cli-session"
    assert binding.session_key == topic_key


@pytest.mark.asyncio
async def test_auto_generated_title_renames_bound_telegram_topic(tmp_path):
    db = storage_handle(tmp_path)
    db.routing.prepare_topic_storage()
    seed_session(db, "sess-topic", "telegram", user_id="208214988")
    db.routing.bind_topic(
        chat_id="208214988",
        thread_id="42",
        user_id="208214988",
        session_key="agent:main:telegram:dm:208214988:42",
        session_id="sess-topic",
    )
    runner = _make_runner(session_db=db)
    runner._telegram_topic_mode_enabled = lambda source: True

    await runner._rename_telegram_topic_for_session_title(
        _make_source(thread_id="42"),
        "sess-topic",
        "  Build   Telegram Topic UX  ",
    )

    runner.adapters[Platform.TELEGRAM].rename_dm_topic.assert_awaited_once_with(
        chat_id="208214988",
        thread_id="42",
        name="Build Telegram Topic UX",
        icon_custom_emoji_id=None,
    )


@pytest.mark.asyncio
async def test_auto_rename_resolves_semantic_icon_from_title(tmp_path, monkeypatch):
    """The lane picks the icon from the title's own words and hands it to the same
    ``rename_dm_topic`` call — no second platform call, no extra model call."""
    db = storage_handle(tmp_path)
    db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(db, "sess-topic", "telegram", user_id="208214988")
    db.routing.bind_topic(
        chat_id="208214988", thread_id="42", user_id="208214988",
        session_key="agent:main:telegram:dm:208214988:42", session_id="sess-topic",
    )
    runner = _make_runner(session_db=db)
    runner._telegram_topic_mode_enabled = lambda source: True
    bot = MagicMock()
    bot.get_forum_topic_icon_stickers = AsyncMock(return_value=(
        SimpleNamespace(emoji="🏠", custom_emoji_id="540210001"),
        SimpleNamespace(emoji="🔧", custom_emoji_id="540210005"),
    ))
    runner.adapters[Platform.TELEGRAM]._bot = bot

    await runner._rename_telegram_topic_for_session_title(
        _make_source(thread_id="42"), "sess-topic", "Home renovation photos")

    runner.adapters[Platform.TELEGRAM].rename_dm_topic.assert_awaited_once_with(
        chat_id="208214988", thread_id="42", name="Home renovation photos",
        icon_custom_emoji_id="540210001",
    )
    bot.get_forum_topic_icon_stickers.assert_awaited_once()


@pytest.mark.asyncio
async def test_auto_rename_no_icon_eligible_leaves_icon_untouched(tmp_path):
    """A title whose faces are absent from the allowed set (or an empty mapping)
    renames with ``icon_custom_emoji_id=None`` — never an empty string, which
    editForumTopic treats as "remove the icon"."""
    db = storage_handle(tmp_path)
    db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(db, "sess-topic", "telegram", user_id="208214988")
    db.routing.bind_topic(
        chat_id="208214988", thread_id="42", user_id="208214988",
        session_key="agent:main:telegram:dm:208214988:42", session_id="sess-topic",
    )
    runner = _make_runner(session_db=db)
    runner._telegram_topic_mode_enabled = lambda source: True
    bot = MagicMock()
    bot.get_forum_topic_icon_stickers = AsyncMock(return_value=(
        SimpleNamespace(emoji="🏠", custom_emoji_id="540210001"),
    ))
    runner.adapters[Platform.TELEGRAM]._bot = bot

    await runner._rename_telegram_topic_for_session_title(
        _make_source(thread_id="42"), "sess-topic", "Trip planning")

    call = runner.adapters[Platform.TELEGRAM].rename_dm_topic.await_args
    assert call.kwargs["icon_custom_emoji_id"] is None
    assert call.kwargs["name"] == "Trip planning"


@pytest.mark.asyncio
async def test_auto_rename_icon_fetch_failure_still_renames(tmp_path):
    """A failing getForumTopicIconStickers must degrade to a name-only rename."""
    db = storage_handle(tmp_path)
    db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(db, "sess-topic", "telegram", user_id="208214988")
    db.routing.bind_topic(
        chat_id="208214988", thread_id="42", user_id="208214988",
        session_key="agent:main:telegram:dm:208214988:42", session_id="sess-topic",
    )
    runner = _make_runner(session_db=db)
    runner._telegram_topic_mode_enabled = lambda source: True
    bot = MagicMock()
    bot.get_forum_topic_icon_stickers = AsyncMock(side_effect=RuntimeError("network down"))
    runner.adapters[Platform.TELEGRAM]._bot = bot

    await runner._rename_telegram_topic_for_session_title(
        _make_source(thread_id="42"), "sess-topic", "Home renovation photos")

    runner.adapters[Platform.TELEGRAM].rename_dm_topic.assert_awaited_once_with(
        chat_id="208214988", thread_id="42", name="Home renovation photos",
        icon_custom_emoji_id=None,
    )


@pytest.mark.asyncio
async def test_operator_declared_topic_is_never_renamed_or_iconed(tmp_path):
    """Operator topics (extra.dm_topics) keep their operator-chosen name and icon:
    the lane returns before any rename/icon edit, exactly as on main."""
    db = storage_handle(tmp_path)
    db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    runner = _make_runner(session_db=db)
    runner._telegram_topic_mode_enabled = lambda source: True

    # The guard looks the method up on type(adapter): a hand-built fake mirrors
    # the real TelegramAdapter surface without importing the plugin.
    class _OperatorTopicAdapter:
        def __init__(self):
            self.rename_dm_topic = AsyncMock()
            self._bot = None

        def _get_dm_topic_info(self, chat_id, thread_id):
            return {"name": "Operator Topic", "thread_id": int(thread_id),
                    "icon_custom_emoji_id": "540210999"}

    operator_adapter = _OperatorTopicAdapter()
    runner.adapters[Platform.TELEGRAM] = operator_adapter

    await runner._rename_telegram_topic_for_session_title(
        _make_source(thread_id="42"), "sess-topic", "Home renovation photos")

    operator_adapter.rename_dm_topic.assert_not_awaited()


@pytest.mark.asyncio
async def test_user_chosen_icon_is_preserved_on_auto_rename(tmp_path):
    """A user-set ad-hoc topic icon (observed via service messages) survives the
    auto-rename: name-only edit, icon left untouched. The Bot API has no
    read-back for the current icon, so protection covers observed icons."""
    db = storage_handle(tmp_path)
    db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(db, "sess-topic", "telegram", user_id="208214988")
    db.routing.bind_topic(
        chat_id="208214988", thread_id="42", user_id="208214988",
        session_key="agent:main:telegram:dm:208214988:42", session_id="sess-topic",
    )
    runner = _make_runner(session_db=db)
    runner._telegram_topic_mode_enabled = lambda source: True
    bot = MagicMock()
    bot.get_forum_topic_icon_stickers = AsyncMock(return_value=(
        SimpleNamespace(emoji="🏠", custom_emoji_id="540210001"),
    ))
    # The user-icon guard reads the method from type(adapter), like the
    # operator-topic guard: set it on a real class, not a MagicMock instance.
    class _UserIconAdapter:
        def __init__(self):
            self.rename_dm_topic = AsyncMock()
            self._bot = bot

        def get_dm_topic_user_icon(self, chat_id, thread_id):
            return "5317777777777"  # user's own icon

    adapter = _UserIconAdapter()
    runner.adapters[Platform.TELEGRAM] = adapter

    await runner._rename_telegram_topic_for_session_title(
        _make_source(thread_id="42"), "sess-topic", "Home renovation photos")

    adapter.rename_dm_topic.assert_awaited_once_with(
        chat_id="208214988", thread_id="42", name="Home renovation photos",
        icon_custom_emoji_id=None,
    )


@pytest.mark.asyncio
async def test_user_cleared_icon_means_no_auto_icon(tmp_path):
    """The user explicitly removed the icon (service message showed none): the
    lane must not re-add one. An empty observed value also blocks auto-icon."""
    db = storage_handle(tmp_path)
    db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(db, "sess-topic", "telegram", user_id="208214988")
    db.routing.bind_topic(
        chat_id="208214988", thread_id="42", user_id="208214988",
        session_key="agent:main:telegram:dm:208214988:42", session_id="sess-topic",
    )
    runner = _make_runner(session_db=db)
    runner._telegram_topic_mode_enabled = lambda source: True
    bot = MagicMock()
    bot.get_forum_topic_icon_stickers = AsyncMock(return_value=(
        SimpleNamespace(emoji="🏠", custom_emoji_id="540210001"),
    ))
    # The user-icon guard reads the method from type(adapter), like the
    # operator-topic guard: set it on a real class, not a MagicMock instance.
    class _ClearedIconAdapter:
        def __init__(self):
            self.rename_dm_topic = AsyncMock()
            self._bot = bot

        def get_dm_topic_user_icon(self, chat_id, thread_id):
            return ""  # user explicitly cleared the icon

    adapter = _ClearedIconAdapter()
    runner.adapters[Platform.TELEGRAM] = adapter

    await runner._rename_telegram_topic_for_session_title(
        _make_source(thread_id="42"), "sess-topic", "Home renovation photos")

    adapter.rename_dm_topic.assert_awaited_once_with(
        chat_id="208214988", thread_id="42", name="Home renovation photos",
        icon_custom_emoji_id=None,
    )


@pytest.mark.asyncio
async def test_topic_created_without_icon_then_auto_title_sends_semantic_icon(tmp_path):
    """Reviewer repro (#130641): the user creates a DM topic with the default (no) icon, the
    adapter sees the forum_topic_created service message, then the session auto-titles. The
    semantic icon must actually be sent (the old cache stored "" and suppressed it)."""
    import sys
    from tests.gateway.conftest import _ensure_telegram_mock

    _ensure_telegram_mock()
    sys.modules.pop("plugins.platforms.telegram.adapter", None)
    from plugins.platforms.telegram.adapter import TelegramAdapter

    db = storage_handle(tmp_path)
    db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(db, "sess-topic", "telegram", user_id="208214988")
    db.routing.bind_topic(
        chat_id="208214988", thread_id="42", user_id="208214988",
        session_key="agent:main:telegram:dm:208214988:42", session_id="sess-topic",
    )
    runner = _make_runner(session_db=db)
    runner._telegram_topic_mode_enabled = lambda source: True
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***", extra={"allow_from": ["208214988"]}))
    adapter._bot = MagicMock()
    adapter._bot.edit_forum_topic = AsyncMock(return_value=True)
    adapter._bot.get_forum_topic_icon_stickers = AsyncMock(return_value=(
        SimpleNamespace(emoji="🏠", custom_emoji_id="540210001"),
    ))
    runner.adapters[Platform.TELEGRAM] = adapter

    created = SimpleNamespace(
        chat=SimpleNamespace(id=208214988, type="private"), message_thread_id=42, date=datetime(2026, 10, 24),
        from_user=SimpleNamespace(id=208214988, is_bot=False),
        forum_topic_created=SimpleNamespace(name="New topic", icon_custom_emoji_id=None))
    await adapter._handle_forum_topic_created(SimpleNamespace(effective_message=created), None)
    await runner._rename_telegram_topic_for_session_title(
        _make_source(thread_id="42"), "sess-topic", "Home renovation photos")

    adapter._bot.edit_forum_topic.assert_awaited_once_with(
        chat_id=208214988, message_thread_id=42, name="Home renovation photos", icon_custom_emoji_id="540210001")


@pytest.mark.asyncio
async def test_auto_rename_disabled_kills_icon_too(tmp_path):
    """``extra.disable_topic_auto_rename`` already blocks the rename; the icon
    lane must not slip an icon edit through when the rename is suppressed."""
    runner = _make_runner()
    runner._telegram_topic_mode_enabled = lambda source: True
    runner.adapters[Platform.TELEGRAM].config = PlatformConfig(
        enabled=True, token="***", extra={"disable_topic_auto_rename": True})

    await runner._rename_telegram_topic_for_session_title(
        _make_source(thread_id="42"), "sess-topic", "Home renovation photos")

    runner.adapters[Platform.TELEGRAM].rename_dm_topic.assert_not_awaited()


@pytest.mark.asyncio
async def test_topic_refuses_unauthorized_user(tmp_path, monkeypatch):
    """Unauthorized DMs cannot flip multi-session mode on."""
    import gateway.run as gateway_run

    db = storage_handle(tmp_path)
    runner = _make_runner(session_db=db)
    runner._is_user_authorized = lambda _source: False  # Deny

    monkeypatch.setattr(
        gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"}
    )

    result = await runner._handle_topic_command(_make_event("/topic"))

    assert "not authorized" in result.lower()
    # Tables must not be created for an unauthorized caller.
    with raw_holder(db)._read_ctx() as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'telegram_dm%'"
            ).fetchall()
        }
    assert tables == set()


# ──────────────────────────────────────────────────────────────────────
# Cross-topic Reply leak / stripped-reply recovery
# ──────────────────────────────────────────────────────────────────────


def _seed_two_topic_bindings(session_db):
    """Create two topics for the same user in topic mode, oldest first."""
    session_db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    # Seed two distinct sessions so the bind FK resolves.
    seed_session(
        session_db, "sess-A", "telegram",
        user_id="208214988",
    )
    seed_session(
        session_db, "sess-B", "telegram",
        user_id="208214988",
    )
    # Old topic A first, then current topic B (so B is "most recent").
    src_a = _make_source(thread_id="111")
    session_db.routing.bind_topic(
        chat_id=src_a.chat_id,
        thread_id=src_a.thread_id,
        user_id=src_a.user_id,
        session_key=build_session_key(src_a),
        session_id="sess-A",
    )
    src_b = _make_source(thread_id="222")
    session_db.routing.bind_topic(
        chat_id=src_b.chat_id,
        thread_id=src_b.thread_id,
        user_id=src_b.user_id,
        session_key=build_session_key(src_b),
        session_id="sess-B",
    )


def test_recover_preserves_unknown_thread_id_for_new_topic(tmp_path):
    # A newly-created Telegram DM topic arrives with a real, previously-unbound
    # message_thread_id. It must become its own session lane rather than being
    # rewritten to whichever older topic was most recently active.
    db = storage_handle(tmp_path)
    _seed_two_topic_bindings(db)
    runner = _make_runner(session_db=db)

    assert runner._recover_telegram_topic_thread_id(_make_source(thread_id="9999")) is None




def test_list_telegram_topic_bindings_for_chat_no_table(tmp_path):
    # Missing topic-mode tables → [] without auto-migrating.
    db = storage_handle(tmp_path)
    assert db.routing.list_topic_bindings_for_chat(chat_id="208214988") == ()
    with raw_holder(db)._read_ctx() as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'telegram_dm%'"
            ).fetchall()
        }
    assert tables == set()


# ---------------------------------------------------------------------------
# Tests for get_telegram_topic_binding_by_session (issue #27166)
# ---------------------------------------------------------------------------

def test_get_telegram_topic_binding_by_session_returns_binding(tmp_path):
    """Reverse lookup by session_id returns the binding row."""
    db = storage_handle(tmp_path)
    db.routing.enable_topic_mode(chat_id="208214988", user_id="208214988")
    seed_session(db, "sess-27166", "telegram", user_id="208214988")
    db.routing.bind_topic(
        chat_id="208214988",
        thread_id="17585",
        user_id="208214988",
        session_key="agent:main:telegram:dm:208214988:17585",
        session_id="sess-27166",
    )

    binding = db.routing.get_topic_binding_for_session(session_id="sess-27166")

    assert binding is not None
    assert binding.chat_id == "208214988"
    assert binding.thread_id == "17585"
    assert binding.session_id == "sess-27166"


# ---------------------------------------------------------------------------
# Test for session-split thread_id recovery (issue #27166)
# ---------------------------------------------------------------------------

