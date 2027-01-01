"""Presence-sensitive exhaustion policy and durable route protection (#110835)."""
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore
from hermes_constants import get_hermes_home


@pytest.fixture
def routed():
    runner = GatewayRunner(GatewayConfig())
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", user_id="42", chat_type="dm")
    entry = runner.session_store.get_or_create_session(source)
    yield runner, source, entry
    runner.session_store.close_all_db_handles()


def policy(value):
    get_hermes_home().joinpath("config.yaml").write_text(value)


@pytest.mark.asyncio
@pytest.mark.parametrize("config,paused", [
    ("{}", False), ("compression: {exhaustion_action: reset}", False),
    ("compression: {exhaustion_action: pause}", True),
    ("compression: {exhaustion_action: invalid}", False),
])
async def test_exhaustion_policy_default_preserves_native_reset(routed, config, paused):
    runner, source, entry = routed
    policy(config)
    reply, after = await runner._hmwa_compression_exhaustion_reset(
        {"compression_exhausted": True}, "too big", entry, entry.session_key, source)
    assert (after.session_id == entry.session_id) is paused
    assert bool(after.metadata.get("compression_paused")) is paused
    if paused:
        assert "/compress" in reply and "/new" in reply and "/resume" in reply
        assert runner.session_store.persistence.sessions.get(entry.session_id).end_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize("config", ["{}", "compression: {exhaustion_action: invalid}",
                                       "compression: {exhaustion_action: null}"])
async def test_existing_pause_is_not_removed_by_missing_or_invalid_setting(routed, config):
    runner, source, entry = routed
    runner.session_store.set_session_metadata(entry.session_key, "compression_paused", True)
    policy(config)
    with patch.object(runner, "_hm_authority_admission", side_effect=AssertionError("admitted paused input")), \
         patch.object(runner, "_prepare_inbound_message_text", side_effect=AssertionError("enriched paused input")):
        runner._hm_admit_event = _admission(source)
        reply = await runner._handle_message(MessageEvent(text="continue", source=source))
    assert "/compress" in reply
    assert runner.session_store.peek_session_id(entry.session_key) == entry.session_id


def _admission(source):
    async def admit(event):
        return event, source, False
    return admit


@pytest.mark.asyncio
async def test_deferred_exhaustion_never_pauses(routed):
    runner, source, entry = routed
    policy("compression: {exhaustion_action: pause}")
    _, after = await runner._hmwa_compression_exhaustion_reset(
        {"compression_exhausted": True, "compression_deferred": True}, "deferred", entry, entry.session_key, source)
    assert after is entry and not after.metadata.get("compression_paused")


@pytest.mark.asyncio
async def test_pause_survives_reopened_sqlite_idle_and_stale_pruning(routed):
    runner, source, entry = routed
    policy("compression: {exhaustion_action: pause}")
    entry.updated_at = datetime.now() - timedelta(days=400)
    clock = entry.updated_at
    await runner._hmwa_compression_exhaustion_reset(
        {"compression_exhausted": True}, "too big", entry, entry.session_key, source)
    assert entry.updated_at == clock
    sessions_dir = runner.session_store.sessions_dir
    runner.session_store.persistence.sessions.end(entry.session_id, "agent_close")
    runner.session_store.close_all_db_handles()
    reopened = SessionStore(sessions_dir, GatewayConfig())
    try:
        assert reopened.prune_old_entries(1) == 0
        loaded = reopened.get_or_create_session(source, touch_activity=False)
        assert loaded.session_id == entry.session_id
        assert loaded.metadata["compression_paused"] is True
    finally:
        reopened.close_all_db_handles()


@pytest.mark.parametrize("cold", [True, False])
@pytest.mark.parametrize("owner", ["matching", "foreign"])
def test_paused_route_follows_only_its_committed_child(routed, cold, owner):
    import json

    from persistence import SessionId
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage

    runner, source, entry = routed
    store = runner.session_store
    db = store.persistence
    key, parent = entry.session_key, entry.session_id
    assert store.set_session_metadata(key, "compression_paused", True)
    assert store.set_manual_fallback(entry, parent, True)
    db.lineage.publish_compression_child(
        parent, CompressionChild(SessionId("child"), "telegram"),
        [NewMessage.from_live({"role": "user", "content": "retained"})], require_compression_lease=False,
    )
    assert db.lineage.tip(parent) == "child"
    if owner == "foreign":
        db.routing.record_session_peer("child", session_key="agent:main:telegram:dm:99", source="telegram",
                                       user_id="99", chat_id="99", chat_type="dm")
    if cold:
        store.close_all_db_handles()
        store = SessionStore(store.sessions_dir, store.config)
    try:
        recovered = store.lookup_by_session_key(key) if cold else store.get_or_create_session(source)
        expected = "child" if owner == "matching" else parent
        assert recovered is not None and recovered.session_id == expected
        assert recovered.metadata["compression_paused"] is True
        assert store.persistence is not None
        rows = store.persistence.routing.load_routing_entries(routing_scope=store._routing_scope())
        assert json.loads(rows[key])["session_id"] == expected
        assert json.loads(rows[key])["metadata"] == {"compression_paused": True, "manual_fallback_index": 0}
    finally:
        if cold:
            store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["paused", "selected-paused", "ordinary", "empty", "rollback", "split", "stale", "other-user", "profile",
                                  "mirror", "linked", "cancel"])
async def test_explicit_topic_restore_commits_binding_with_route(routed, tmp_path, monkeypatch, case):
    import json
    from dataclasses import replace
    from unittest.mock import Mock

    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_session

    runner, source, _ = routed
    source = replace(source, thread_id="7")
    store = runner.session_store
    db = store.persistence
    key = runner._session_key_for_source(source)
    lane = dict(chat_id=source.chat_id, thread_id=source.thread_id)
    db.routing.enable_topic_mode(chat_id=source.chat_id, user_id=source.user_id)
    old = None
    if case != "empty":
        old = store.get_or_create_session(source)
        if case != "ordinary":
            assert store.set_session_metadata(key, "compression_paused", True)
        if case in ("selected-paused", "rollback"):
            assert store.set_manual_fallback(old, old.session_id, True)
        db.routing.bind_topic(**lane, user_id=source.user_id, session_id=old.session_id, session_key=key)
    seed_session(db, "restorable", "telegram", user_id="99" if case == "other-user" else source.user_id,
                 profile_name="foreign" if case == "profile" else None)
    if case == "linked":
        db.routing.bind_topic(chat_id=source.chat_id, thread_id="8", user_id=source.user_id,
                              session_id="restorable", session_key="other")
    if case == "mirror":
        monkeypatch.setattr(store, "_save_sessions_json", Mock(side_effect=OSError("mirror unavailable")))
    if case == "rollback":
        raw_holder(db)._execute_write(lambda conn: conn.execute("""
            CREATE TRIGGER reject_restore BEFORE INSERT ON gateway_routing
            BEGIN SELECT RAISE(ABORT, 'route unavailable'); END
        """))
    if case == "stale":
        assert old is not None
        db.routing.upsert_routing_entry(key, json.dumps({**old.to_dict(), "session_id": "newer"}),
                                        routing_scope=store._routing_scope())
    other = lookup = None
    if case == "split":
        other = open_persistence(profile_scope(home=tmp_path / "split"))
        monkeypatch.setattr(type(store), "_routing_persistence", other)
        lookup = Mock(wraps=store.lookup_by_session_key)
        monkeypatch.setattr(store, "lookup_by_session_key", lookup)
    before = db.routing.load_routing_entries(routing_scope=store._routing_scope())
    evict = Mock()
    monkeypatch.setattr(runner, "_evict_cached_agent", evict)
    event = MessageEvent(text="/topic restorable", source=source)
    try:
        if case == "cancel":
            import asyncio
            import threading

            entered, release = asyncio.Event(), threading.Event()
            commit, loop = store.commit_topic_route, asyncio.get_running_loop()

            def blocked(*args):
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
                return commit(*args)

            monkeypatch.setattr(store, "commit_topic_route", blocked)
            runner._hm_admit_event = _admission(source)
            task = asyncio.create_task(runner._restore_telegram_topic_session(event, "restorable"))
            try:
                await asyncio.wait_for(entered.wait(), 3)
                with patch.object(runner, "_hm_authority_admission", side_effect=AssertionError("admitted input")):
                    refusal = await runner._handle_message(MessageEvent(text="wait", source=source))
                    assert "retry" in refusal.lower()
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            finally:
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
            reply = None
        else:
            reply = await runner._restore_telegram_topic_session(event, "restorable")
    finally:
        if other is not None:
            other.close()
    rows = db.routing.load_routing_entries(routing_scope=store._routing_scope())
    binding = db.routing.get_topic_binding(**lane)
    if case in ("rollback", "split", "stale", "other-user", "profile", "linked"):
        assert old is not None and reply is not None
        assert "Session restored" not in reply
        if lookup is not None:
            lookup.assert_not_called()
        assert rows == before and binding.session_id == old.session_id
        assert store._entries[key] is old and old.metadata["compression_paused"] is True
        assert db.sessions.get(old.session_id).end_reason is None
        evict.assert_not_called()
    else:
        if case != "cancel":
            assert reply is not None and "Session restored" in reply
        assert binding.session_id == "restorable" == store.peek_session_id(key)
        assert json.loads(rows[key])["session_id"] == "restorable"
        assert json.loads(rows[key])["metadata"] == {}
        if old is not None:
            assert db.sessions.get(old.session_id).end_reason == "session_switch"
            evict.assert_called_once_with(key)
        reopened = SessionStore(store.sessions_dir, store.config)
        try:
            assert reopened.peek_session_id(key) == "restorable"
        finally:
            reopened.close_all_db_handles()


@pytest.mark.asyncio
async def test_selected_first_auto_reset_failure_holds_input_until_recovery(routed, monkeypatch):
    from unittest.mock import Mock

    from gateway.session_compression_pause import is_paused

    runner, source, entry = routed
    store, key = runner.session_store, entry.session_key
    policy("compression: {exhaustion_action: reset}")
    assert store.set_manual_fallback(entry, entry.session_id, True)
    before = entry.to_dict()
    pending = MessageEvent(text="already accepted", source=source)
    runner._session_state(key).conversation.queued_events.append(pending)
    event = MessageEvent(text="exhausted", source=source)
    runner._hm_admit_event = _admission(source)
    with monkeypatch.context() as down:
        down.setattr(type(store._routing_persistence.routing), "replace_routing_entries",
                    Mock(side_effect=OSError("primary down")))
        evict = Mock()
        down.setattr(runner, "_evict_cached_agent", evict)
        reply, after = await runner._hmwa_compression_exhaustion_reset(
            {"compression_exhausted": True}, "too big", entry, key, source, event)
        assert "persist" in reply and "paused" in reply and event._compression_paused
        assert after is entry and is_paused(entry) and entry.to_dict() == before
        reopened = SessionStore(store.sessions_dir, store.config)
        try:
            persisted = reopened.lookup_by_session_key(key)
            assert persisted is not None and persisted.to_dict() == before and not is_paused(persisted)
        finally:
            reopened.close_all_db_handles()
        with patch.object(runner, "_hm_authority_admission", side_effect=AssertionError("admitted paused input")):
            assert "paused" in await runner._handle_message(MessageEvent(text="continue", source=source))
        assert list(runner._overflow_queue(key)) == [pending]
        evict.assert_not_called()
    await runner._handle_reset_command(MessageEvent(text="/new", source=source))
    fresh = store.lookup_by_session_key(key)
    assert fresh is not None and fresh.session_id != entry.session_id
    assert not is_paused(fresh) and "manual_fallback_index" not in fresh.metadata


@pytest.mark.asyncio
async def test_paused_new_accepts_typed_confirmation(routed, monkeypatch):
    from approval import slash_confirm

    runner, source, entry = routed
    key = entry.session_key
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "42")
    policy("approvals: {destructive_slash_confirm: true}")
    assert runner.session_store.set_session_metadata(key, "compression_paused", True)
    try:
        prompt = await runner._handle_message(MessageEvent(text="/new", source=source))
        assert prompt and slash_confirm.get_pending(key)["command"] == "new"
        assert "/compress" in await runner._handle_message(MessageEvent(text="unrelated", source=source))
        assert runner.session_store.peek_session_id(key) == entry.session_id
        await runner._handle_message(MessageEvent(text="approve", source=source))
        assert not slash_confirm.get_pending(key)
        fresh = runner.session_store.lookup_by_session_key(key)
        assert fresh.session_id != entry.session_id and not fresh.metadata.get("compression_paused")
    finally:
        slash_confirm.clear(key)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["empty", "ordinary", "paused", "wrong-user"])
async def test_secondary_topic_restore_after_restart(routed, tmp_path, monkeypatch, case):
    from dataclasses import replace
    from gateway.run import _profile_runtime_scope
    from tests.fixtures.storage_seed import seed_session

    runner, original, _ = routed
    store = runner.session_store
    runner.config.multiplex_profiles = True
    secondary = tmp_path / "profiles" / "research"
    secondary.mkdir(parents=True)
    monkeypatch.setattr("hermes_cli.profiles._get_profiles_root", lambda: secondary.parent)
    source = replace(original, thread_id="7", profile="research")
    lane = dict(profile_name="research", chat_id=source.chat_id, thread_id=source.thread_id)
    with _profile_runtime_scope(secondary, hydrate_secrets=False):
        db = runner.persistence
        db.routing.enable_topic_mode(profile_name="research", chat_id=source.chat_id, user_id=source.user_id)
        key = runner._session_key_for_source(source)
        assert db.serves_same_store(store._persistence_for_key(key)) and not db.serves_same_store(store._routing_persistence)
        old = None
        if case != "empty":
            old = store.get_or_create_session(source).session_id
            db.routing.bind_topic(**lane, user_id=source.user_id, session_id=old, session_key=key)
            if case == "paused":
                assert store.set_session_metadata(key, "compression_paused", True)
        seed_session(db, "restorable", "telegram", user_id="99" if case == "wrong-user" else source.user_id,
                     profile_name="research")
        event = MessageEvent(text="/topic restorable", source=source)
        reply = await runner._restore_telegram_topic_session(event, "restorable")
        allowed = case in ("empty", "ordinary")
        assert ("Session restored" in reply) is allowed
        assert store._routing_persistence.routing.get_topic_binding(**lane) is None
    store.close_all_db_handles()
    runner.session_store = SessionStore(store.sessions_dir, runner.config)
    with _profile_runtime_scope(secondary, hydrate_secrets=False):
        binding = runner.persistence.routing.get_topic_binding(**lane)
        assert binding.session_id == ("restorable" if allowed else old)
        active = runner.session_store.get_or_create_session(source)
        if allowed:
            active = await runner._hmwa_heal_telegram_topic_binding(source, active, key)
        assert active.session_id == binding.session_id
        assert bool(active.metadata.get("compression_paused")) is (case == "paused")


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent", [False, True])
async def test_topic_restore_from_legacy_only_route(routed, concurrent):
    import json
    from dataclasses import replace
    from tests.fixtures.storage_seed import seed_session

    runner, source, _ = routed
    source = replace(source, thread_id="7")
    store = runner.session_store
    old = store.get_or_create_session(source)
    key = old.session_key
    lane = dict(chat_id=source.chat_id, thread_id=source.thread_id)
    db = store.persistence
    db.routing.enable_topic_mode(chat_id=source.chat_id, user_id=source.user_id)
    db.routing.bind_topic(**lane, user_id=source.user_id, session_id=old.session_id, session_key=key)
    seed_session(db, "restorable", "telegram", user_id=source.user_id)
    scope = store._routing_scope()
    db.routing.replace_routing_entries({}, routing_scope=scope)
    (store.sessions_dir / "sessions.json").write_text(json.dumps({key: old.to_dict()}))
    store.close_all_db_handles()
    runner.session_store = store = SessionStore(store.sessions_dir, store.config)
    db = store.persistence
    assert store.peek_session_id(key) == old.session_id
    assert key not in db.routing.load_routing_entries(routing_scope=scope)
    if concurrent:
        db.routing.upsert_routing_entry(key, json.dumps({**old.to_dict(), "session_id": "newer"}), routing_scope=scope)
    event = MessageEvent(text="/topic restorable", source=source)
    reply = await runner._restore_telegram_topic_session(event, "restorable")
    assert ("Session restored" in reply) is not concurrent
    rows = db.routing.load_routing_entries(routing_scope=scope)
    assert json.loads(rows[key])["session_id"] == ("newer" if concurrent else "restorable")
    assert db.routing.get_topic_binding(**lane).session_id == (old.session_id if concurrent else "restorable")


@pytest.mark.asyncio
async def test_initial_primary_failure_pauses_only_in_process(routed, monkeypatch):
    runner, source, entry = routed
    assert runner.session_store.mark_resume_pending(entry.session_key, "restart_timeout")
    marked_at = entry.last_resume_marked_at
    policy("compression: {exhaustion_action: pause}")
    routing = runner.session_store._routing_persistence.routing
    monkeypatch.setattr(type(routing), "replace_routing_entries", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    reply, after = await runner._hmwa_compression_exhaustion_reset(
        {"compression_exhausted": True}, "too big", entry, entry.session_key, source)
    assert after.session_id == entry.session_id
    assert after.metadata["compression_paused"] is True
    assert after.resume_pending and after.resume_reason == "restart_timeout" and after.last_resume_marked_at == marked_at
    assert "restart" in reply.lower() and "not" in reply.lower()
    runner._hm_admit_event = _admission(source)
    assert "/compress" in await runner._handle_message(MessageEvent(text="still blocked", source=source))


@pytest.mark.parametrize("operation", ["reset", "switch", "adopt"])
def test_primary_failure_keeps_paused_route_and_resources(routed, monkeypatch, operation):
    runner, _source, entry = routed
    store = runner.session_store
    store.set_session_metadata(entry.session_key, "compression_paused", True)
    routing = store._routing_persistence.routing
    monkeypatch.setattr(type(routing), "replace_routing_entries", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        if operation == "reset":
            store.reset_session(entry.session_key)
        elif operation == "switch":
            store.switch_session(entry.session_key, "other", preserve_prompt_pin=False)
        else:
            store.adopt_compression_child(entry.session_key, entry.session_id, "child")
    assert store.lookup_by_session_key(entry.session_key) is entry
    assert entry.metadata["compression_paused"] is True
    assert store.persistence.sessions.get(entry.session_id).end_reason is None


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_primary", [True, False])
async def test_paused_new_commits_before_native_teardown(routed, monkeypatch, fail_primary):
    from unittest.mock import AsyncMock, Mock

    from gateway import slash_commands_session

    runner, source, entry = routed
    store, key = runner.session_store, entry.session_key
    store.set_session_metadata(key, "compression_paused", True)
    routing = store._routing_persistence.routing
    if fail_primary:
        monkeypatch.setattr(type(routing), "replace_routing_entries", Mock(side_effect=OSError("disk")))
    cleanup, reset_tools, interrupt = AsyncMock(), Mock(), Mock()
    monkeypatch.setattr(runner, "_cleanup_old_agent_for_reset", cleanup)
    monkeypatch.setattr(slash_commands_session, "_reset_process_scoped_tool_state", reset_tools)
    monkeypatch.setattr("agent.subagents.background.interrupt_for_session", interrupt)
    event = MessageEvent(text="/new", source=source)
    await runner._handle_reset_command(event)
    if fail_primary:
        assert store.lookup_by_session_key(key) is entry and entry.metadata["compression_paused"]
        cleanup.assert_not_called()
        reset_tools.assert_not_called()
        interrupt.assert_not_called()
        assert not getattr(event, "_interrupt_accepted", False)
    else:
        assert store.peek_session_id(key) != entry.session_id
        cleanup.assert_awaited_once_with(key)
        reset_tools.assert_called_once()
        interrupt.assert_called_once_with(session_key=key, reason="session_reset", parent_session_id=entry.session_id)
        assert event._interrupt_accepted


def test_mirror_failure_after_primary_commit_is_nonfatal(routed, monkeypatch):
    runner, _source, entry = routed
    store = runner.session_store
    store.set_session_metadata(entry.session_key, "compression_paused", True)
    monkeypatch.setattr(store, "_save_sessions_json", lambda *a: (_ for _ in ()).throw(OSError("mirror")))
    new = store.reset_session(entry.session_key)
    assert new.session_id != entry.session_id
    assert not new.metadata.get("compression_paused")
    data = store._routing_persistence.routing.load_routing_entries(routing_scope=store._routing_scope())
    import json
    assert json.loads(data[entry.session_key])["session_id"] == new.session_id


def test_source_profile_environment_and_managed_policy(routed, tmp_path, monkeypatch):
    from gateway.session_compression_pause import exhaustion_action
    runner, source, _ = routed
    other = tmp_path / "other"
    other.mkdir()
    other.joinpath("config.yaml").write_text("compression: {exhaustion_action: '${PAUSE_ACTION}'}")
    other.joinpath(".env").write_text("PAUSE_ACTION=pause\n")
    source.profile = "other"
    runner.config.multiplex_profiles = True
    monkeypatch.setattr(runner, "_resolve_profile_home_for_source", lambda s: other)
    monkeypatch.setenv("PAUSE_ACTION", "reset")
    assert exhaustion_action(runner, source) == "pause"
    managed = tmp_path / "managed"
    managed.mkdir()
    managed.joinpath("config.yaml").write_text("compression: {exhaustion_action: reset}")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    assert exhaustion_action(runner, source) == "reset"


def test_non_recovery_switch_does_not_clear_pause(routed):
    runner, _source, entry = routed
    runner.session_store.set_session_metadata(entry.session_key, "compression_paused", True)
    after = runner.session_store.switch_session(entry.session_key, "handed-off", preserve_prompt_pin=False)
    assert after.metadata["compression_paused"] is True


def test_retired_primary_does_not_authorize_pause_clear(routed, monkeypatch):
    from gateway.session_compression_pause import set_pause
    runner, _, entry = routed
    store = runner.session_store
    assert set_pause(store, entry.session_key, entry.session_id, True)
    routing = store._routing_persistence.routing
    monkeypatch.setattr(type(routing), "replace_routing_entries", lambda *a, **k: {entry.session_key})
    with pytest.raises(OSError):
        set_pause(store, entry.session_key, entry.session_id, False)
    assert entry.metadata["compression_paused"] is True


def test_paused_crash_marker_never_schedules_a_synthetic_turn(routed):
    from gateway.session_compression_pause import set_pause
    runner, _, entry = routed
    store = runner.session_store
    assert store.mark_turn_active(entry.session_key)
    assert set_pause(store, entry.session_key, entry.session_id, True)
    assert store.recover_interrupted_turns() == 0
    assert not entry.active_turn_token and not entry.resume_pending
    assert not store.mark_resume_pending(entry.session_key)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["paused", "legacy-paused", "interrupted"])
async def test_cold_restart_after_shutdown_premark(routed, state):
    import asyncio
    from unittest.mock import AsyncMock

    from gateway.session_compression_pause import is_paused, set_pause
    from tests.gateway.restart_test_helpers import make_restart_runner

    runner, _, entry = routed
    store, key = runner.session_store, entry.session_key
    # Shutdown marks the running turn before waiting for it to drain.
    assert store.mark_resume_pending(key, "restart_timeout")
    assert entry.resume_pending and entry.last_resume_marked_at is not None
    if state == "paused":
        assert set_pause(store, key, entry.session_id, True)
    elif state == "legacy-paused":
        # Older stores can have both flags, even if new writers retire the marker.
        assert store.set_session_metadata(key, "compression_paused", True)
    store.close_all_db_handles()

    boot, adapter = make_restart_runner()
    adapter.handle_message = AsyncMock()
    boot.session_store = SessionStore(store.sessions_dir, GatewayConfig())
    try:
        restored = boot.session_store.lookup_by_session_key(key)
        assert restored is not None and restored.session_id == entry.session_id
        assert is_paused(restored) == (state != "interrupted")
        with patch("gateway.restart_loop_guard.check_and_record", return_value=False) as guard:
            candidates = boot._resume_pending_candidates()
            scheduled = boot._schedule_resume_pending_sessions()
            claimed = boot._is_session_running(key)
            await asyncio.gather(*boot._background_tasks)
        if state == "interrupted":
            assert candidates == [restored] and scheduled == 1 and claimed
            adapter.handle_message.assert_awaited_once()
            return
        assert candidates == []
        assert scheduled == 0 and not claimed
        guard.assert_not_called()
        adapter.handle_message.assert_not_awaited()
        if state == "legacy-paused":
            assert restored.resume_pending and restored.resume_reason == "restart_timeout"
        else:
            for route in (entry, restored):
                assert not route.resume_pending and route.resume_reason is None and route.last_resume_marked_at is None
    finally:
        boot.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_stale_explicit_reset_cannot_rotate_the_replacement(routed, monkeypatch):
    from gateway import session_compression_pause as pause
    runner, source, entry = routed
    store, key = runner.session_store, entry.session_key
    assert pause.set_pause(store, key, entry.session_id, True)

    def change_route(*args):
        store.switch_session(key, "replacement", clear_compression_pause=True)
        return "reset"

    monkeypatch.setattr(pause, "exhaustion_action", change_route)
    notice = await pause.gate_message(runner, MessageEvent(text="next", source=source), source, key)
    assert store.peek_session_id(key) == "replacement"
    assert notice and "changed" in notice.lower()


@pytest.mark.asyncio
async def test_cancelled_pause_joins_primary_before_releasing_turn(routed, monkeypatch):
    import asyncio
    import threading
    from gateway.session_compression_pause import is_paused
    runner, source, entry = routed
    policy("compression: {exhaustion_action: pause}")
    store = runner.session_store
    routing = type(store._routing_persistence.routing)
    write = routing.replace_routing_entries
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    before = entry.metadata

    def blocked(*args, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return write(*args, **kwargs)

    monkeypatch.setattr(routing, "replace_routing_entries", blocked)
    task = asyncio.create_task(runner._hmwa_compression_exhaustion_reset(
        {"compression_exhausted": True}, "too big", entry, entry.session_key, source))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert entry.metadata is before and not is_paused(entry)
        for _ in range(2):
            task.cancel()
            await asyncio.sleep(0)
        settled_early = task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not settled_early
    assert is_paused(entry) and "compression_paused" not in before


@pytest.mark.asyncio
async def test_local_pause_survives_cold_authority_restore(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gateway import run
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from gateway.session_compression_pause import set_pause
    from approval.gate import clear_session
    monkeypatch.setattr(run, "_load_gateway_config", lambda: {"platform_toolsets": {"cli": []}})
    def make_runner():
        store = SessionStore(tmp_path / "sessions", GatewayConfig())
        return SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False)
    first = make_runner()
    authority = await initialize_session_authority(first, profile_id=str(tmp_path), instance_id="first")
    actor = SessionActor("owner", str(tmp_path), frozenset({"session:create", "session:read"}), "socket")
    ref = create_local_session(authority, actor, {"source": "cli", "cwd": str(tmp_path),
        "model": "frozen", "toolsets": [], "request_id": "paused"})
    route = authority.sessions[ref.session_id].route
    assert set_pause(first.session_store, route, ref.session_id, True)
    second = make_runner()
    try:
        cold = await initialize_session_authority(second, profile_id=str(tmp_path), instance_id="second")
        assert ref.session_id in cold.sessions
        assert second.session_store.lookup_by_session_key(route).metadata["compression_paused"] is True
    finally:
        clear_session(route)
        first.session_store.close_all_db_handles()
        second.session_store.close_all_db_handles()
