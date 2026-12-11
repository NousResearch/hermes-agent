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


@pytest.mark.asyncio
async def test_initial_primary_failure_pauses_only_in_process(routed, monkeypatch):
    runner, source, entry = routed
    policy("compression: {exhaustion_action: pause}")
    routing = runner.session_store._routing_persistence.routing
    monkeypatch.setattr(type(routing), "replace_routing_entries", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    reply, after = await runner._hmwa_compression_exhaustion_reset(
        {"compression_exhausted": True}, "too big", entry, entry.session_key, source)
    assert after.session_id == entry.session_id
    assert after.metadata["compression_paused"] is True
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
    authority = await initialize_session_authority(first, profile_id="fixture", instance_id="first")
    actor = SessionActor("owner", "fixture", frozenset({"session:create", "session:read"}), "socket")
    ref = create_local_session(authority, actor, {"source": "cli", "cwd": str(tmp_path),
        "model": "frozen", "toolsets": [], "request_id": "paused"})
    route = authority.sessions[ref.session_id].route
    assert set_pause(first.session_store, route, ref.session_id, True)
    second = make_runner()
    try:
        cold = await initialize_session_authority(second, profile_id="fixture", instance_id="second")
        assert ref.session_id in cold.sessions
        assert second.session_store.lookup_by_session_key(route).metadata["compression_paused"] is True
    finally:
        clear_session(route)
        first.session_store.close_all_db_handles()
        second.session_store.close_all_db_handles()
