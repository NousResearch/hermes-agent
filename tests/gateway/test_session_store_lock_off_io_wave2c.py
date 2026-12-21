"""Off-lock storage I/O regression tests for Wave 2C SessionStore._lock sites."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionEntry, SessionSource, SessionStore
from tests.gateway.test_session_store_lock_off_io import _FakeRouting, _fake_routing_store, _make_store


@pytest.fixture
def raise_on_any_locked_io(monkeypatch):
    """The I/O guard in raise mode with nothing allowlisted: storage I/O under ``SessionStore._lock`` raises."""
    from persistence.core import io_guard

    monkeypatch.setattr(io_guard, "_mode", "raise")
    monkeypatch.setattr(io_guard, "allowlist", frozenset)


def _seeded_cold_store(tmp_path, *sources):
    """A cold store (index not loaded yet) over routes a first store committed for *sources*."""
    seeding = _make_store(tmp_path)
    entries = [seeding.get_or_create_session(source) for source in sources]
    return SessionStore(tmp_path / "sessions", GatewayConfig()), entries


def _dm(platform=Platform.TELEGRAM, chat_id="1", **fields):
    return SessionSource(platform=platform, chat_id=chat_id, user_id="u1", chat_type="dm", **fields)


@pytest.mark.parametrize("sweep", ["prune_old_entries", "recover_interrupted_turns", "discard_active_turn_markers"])
def test_cold_index_sweeps_do_no_storage_io_under_the_lock(sweep, tmp_path, raise_on_any_locked_io):
    store, _ = _seeded_cold_store(tmp_path, _dm())
    {"prune_old_entries": lambda: store.prune_old_entries(7),
     "recover_interrupted_turns": store.recover_interrupted_turns,
     "discard_active_turn_markers": store.discard_active_turn_markers}[sweep]()
    assert store._loaded


def test_whole_index_verdicts_persist_after_the_lock_is_released(tmp_path, raise_on_any_locked_io):
    store, (entry,) = _seeded_cold_store(tmp_path, _dm())
    store._ensure_loaded()
    with store._lock:
        store._entries[entry.session_key].active_turn_token = "crash-left"
        store._entries[entry.session_key].active_turn_started_at = datetime.now(UTC)
    assert store.recover_interrupted_turns() == 1
    store._entries[entry.session_key].updated_at = datetime.now() - timedelta(days=30)
    assert store.prune_old_entries(7) == 1
    assert SessionStore(tmp_path / "sessions", GatewayConfig()).peek_session_id(entry.session_key) is None


def test_compression_reroutes_of_a_cold_index_persist_off_the_lock(tmp_path, raise_on_any_locked_io):
    store, (first, second) = _seeded_cold_store(tmp_path, _dm(chat_id="1"), _dm(chat_id="2"))
    assert store.advance_compression_session(first.session_key, first.session_id, "sid-child-1") is not None
    store._publish_transcript_reroute(second.session_id, "sid-child-2")
    reloaded = SessionStore(tmp_path / "sessions", GatewayConfig())
    assert reloaded.peek_session_id(first.session_key) == "sid-child-1"
    assert reloaded.peek_session_id(second.session_key) == "sid-child-2"


def test_legacy_slack_adoption_moves_the_route_off_the_lock(tmp_path, raise_on_any_locked_io):
    legacy = _dm(Platform.SLACK, chat_id="D1")
    store, (old,) = _seeded_cold_store(tmp_path, legacy)
    scoped = _dm(Platform.SLACK, chat_id="D1", scope_id="T1")
    key = store._generate_session_key(scoped)
    store._adopt_legacy_slack_entry(scoped, key)
    reloaded = SessionStore(tmp_path / "sessions", GatewayConfig())
    assert reloaded.peek_session_id(key) == old.session_id
    assert reloaded.peek_session_id(old.session_key) is None


def test_a_fast_save_of_the_legacy_slack_key_never_restores_it_after_adoption(tmp_path, monkeypatch):
    paused, release = threading.Event(), threading.Event()
    store = _make_store(tmp_path)
    scoped = _dm(Platform.SLACK, chat_id="D1", scope_id="T1")
    legacy_key = store._legacy_slack_session_key(scoped)
    legacy = SessionEntry(session_key=legacy_key, session_id="sid-old",
                          created_at=datetime.now(UTC), updated_at=datetime.now(UTC),
                          origin=_dm(Platform.SLACK, chat_id="D1"), platform=Platform.SLACK, chat_type="dm")
    store._loaded = store._routing_db_loaded = True
    store._entries = {legacy_key: legacy}
    routing = _FakeRouting({legacy_key: json.dumps(legacy.to_dict())})
    _fake_routing_store(monkeypatch, routing)
    fake = SessionStore._routing_persistence.fget(store)

    def _routing_persistence(_self):
        if threading.current_thread().name == "stale" and not paused.is_set():
            paused.set()
            assert release.wait(5.0)
        return fake

    monkeypatch.setattr(SessionStore, "_routing_persistence", property(_routing_persistence))
    monkeypatch.setattr(store, "_record_gateway_session_peer", lambda *a, **k: None)
    key = store._generate_session_key(scoped)
    stale = threading.Thread(target=store.update_session, args=(legacy_key,), name="stale", daemon=True)
    stale.start()
    try:
        assert paused.wait(5.0)
        store._adopt_legacy_slack_entry(scoped, key)
    finally:
        release.set()
        stale.join(5.0)
    assert not stale.is_alive()
    assert legacy_key not in routing.rows and legacy_key not in store._entries
    assert json.loads(routing.rows[key])["session_id"] == "sid-old"


class _GuardedLineage:
    """Bot Chat storage reads that report themselves to the I/O guard, as the real store's do."""

    def __init__(self, row):
        self.row = row

    def lineage(self, session_id):
        from persistence.core.io_guard import check_storage_io
        check_storage_io("read")
        return [session_id]

    def get(self, session_id):
        from persistence.core.io_guard import check_storage_io
        check_storage_io("read")
        return self.row


def test_bot_chat_release_reads_the_route_without_storage_io_under_the_lock(tmp_path, raise_on_any_locked_io):
    from gateway.session_bot import release_superseded_bot_chat

    store, (entry,) = _seeded_cold_store(tmp_path, _dm())
    guarded = _GuardedLineage(SimpleNamespace(title="Bot Chat", created_source="gui", source="telegram"))
    release_superseded_bot_chat(SimpleNamespace(lineage=guarded, sessions=guarded), store,
                                entry.session_key, entry.session_id)
    assert store.peek_session_id(entry.session_key) == entry.session_id


@pytest.mark.asyncio
async def test_crash_left_reply_ledger_loads_the_index_off_the_lock(tmp_path, raise_on_any_locked_io):
    from gateway.run import GatewayRunner
    from gateway.session import AsyncSessionStore

    seeding = _make_store(tmp_path)
    entry = seeding.get_or_create_session(_dm())
    token = seeding.mark_turn_active(entry.session_key)
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    judged = []
    runner = SimpleNamespace(session_store=store, async_session_store=AsyncSessionStore(store),
                             _crash_left_reply=lambda *a, active_token, **k: judged.append(active_token))
    assert await GatewayRunner._ledger_crash_left_replies(runner, 3600) == 0
    assert judged == [token]


@pytest.mark.asyncio
async def test_local_session_restores_prove_their_route_off_the_lock(tmp_path, monkeypatch):
    """Startup preparation (``_prepare``) and both ``publish_local_session`` branches load the index
    and run the stray-route check (a state.db read) before taking ``SessionStore._lock``."""
    from gateway import run
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from gateway.session_local_recovery import restore_local_session
    from persistence.core import io_guard

    monkeypatch.setattr(run, "_load_gateway_config", lambda: {"platform_toolsets": {"cli": []}})

    def runner():
        store = SessionStore(tmp_path / "sessions", GatewayConfig())
        return SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False)

    authority = await initialize_session_authority(runner(), profile_id="fixture", instance_id="first")
    actor = SessionActor("owner", "fixture", frozenset({"session:create", "session:read"}), "socket")
    ref = create_local_session(authority, actor, {"request_id": "r", "source": "gui", "cwd": str(tmp_path),
                                                  "model": "frozen", "toolsets": []})
    monkeypatch.setattr(io_guard, "_mode", "raise")
    monkeypatch.setattr(io_guard, "allowlist", frozenset)
    second = runner()
    cold = await initialize_session_authority(second, profile_id="fixture", instance_id="second")
    store, route = second.session_store, cold.sessions[ref.session_id].route
    target = store._entries[route].session_id
    store._entries[route].session_id = "stray-sid"
    restore_local_session(cold, ref.session_id)
    assert store._entries[route].session_id == target
    del cold.sessions[ref.session_id]
    restore_local_session(cold, ref.session_id)
    assert cold.sessions[ref.session_id].route == route and store._entries[route].session_id == target


def test_async_store_calls_introspect_as_coroutine_functions_named_after_the_store_method(tmp_path):
    """Bear P2: AsyncSessionStore methods stay real ``async def`` callables, not opaque call objects."""
    import asyncio
    import inspect

    from gateway.session import AsyncSessionStore, session_store_sync_target

    store = _make_store(tmp_path)
    call = AsyncSessionStore(store).get_or_create_session
    assert inspect.iscoroutinefunction(call)
    assert call.__name__ == "get_or_create_session"
    assert call.__qualname__ == SessionStore.get_or_create_session.__qualname__
    assert call.__doc__ == SessionStore.get_or_create_session.__doc__
    assert inspect.signature(call) == inspect.signature(store.get_or_create_session)
    assert session_store_sync_target(call) == store.get_or_create_session
    entry = asyncio.run(call(_dm()))
    assert store.peek_session_id(entry.session_key) == entry.session_id


@pytest.mark.asyncio
async def test_default_store_calls_still_run_in_the_background_pool(tmp_path):
    from gateway.session import AsyncSessionStore

    store = _make_store(tmp_path)
    loop_thread, seen = threading.current_thread(), []
    store.peek_session_id = lambda key: seen.append(threading.current_thread()) or key
    assert await AsyncSessionStore(store).peek_session_id("k") == "k"
    assert seen and seen[0] is not loop_thread


@pytest.mark.asyncio
async def test_async_overrides_are_awaited_as_is_and_carry_no_sync_target(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from gateway.session import AsyncSessionStore, session_store_sync_target

    store = _make_store(tmp_path)
    async_store = AsyncSessionStore(store)

    async def patched_on_store(key):
        return ("store", key, threading.current_thread())

    monkeypatch.setattr(store, "peek_session_id", patched_on_store)
    assert async_store.peek_session_id is patched_on_store
    assert session_store_sync_target(async_store.peek_session_id) is None
    assert await async_store.peek_session_id("k") == ("store", "k", threading.current_thread())

    override = AsyncMock(return_value="patched")
    monkeypatch.setattr(async_store, "load_transcript", override)
    assert async_store.load_transcript is override
    assert session_store_sync_target(override) is None
    assert await async_store.load_transcript("sid") == "patched"


def test_sync_target_trusts_only_the_store_wrapper_not_decorators_that_copy_its_marker(tmp_path):
    """A ``functools.wraps`` decorator copies ``__dict__`` (and the marker); identity on the
    wrapper's code keeps setup callers from bypassing the decorator."""
    import functools

    from gateway.session import SESSION_STORE_SYNC_ATTR, AsyncSessionStore, session_store_sync_target

    call = AsyncSessionStore(_make_store(tmp_path)).peek_session_id

    @functools.wraps(call)
    async def decorated(*args, **kwargs):
        return await call(*args, **kwargs)

    assert getattr(decorated, SESSION_STORE_SYNC_ATTR, None) is not None
    assert session_store_sync_target(decorated) is None

    async def forged(*args, **kwargs):
        return None

    setattr(forged, SESSION_STORE_SYNC_ATTR, print)
    assert session_store_sync_target(forged) is None
    assert session_store_sync_target(lambda: None) is None
    assert session_store_sync_target(None) is None


def test_non_callable_store_attributes_pass_through(tmp_path):
    from gateway.session import AsyncSessionStore

    store = _make_store(tmp_path)
    assert AsyncSessionStore(store).sessions_dir is store.sessions_dir
