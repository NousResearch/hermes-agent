"""Wave 2A: SessionStore._ensure_loaded() and hot read-only accessors never hold SessionStore._lock
across SQLite or filesystem I/O (and concurrent cold-load + write never clobbers newer entries)."""

from __future__ import annotations

from datetime import UTC, datetime
import threading

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionEntry, SessionSource, SessionStore


def _make_store(tmp_path) -> SessionStore:
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    return SessionStore(sessions_dir, GatewayConfig())


def test_cold_load_does_not_hold_session_store_lock_during_db_read(tmp_path, monkeypatch):
    """While one thread is blocked inside the SQLite routing load, another thread can acquire
    ``SessionStore._lock`` immediately without waiting on the database read."""
    store = _make_store(tmp_path)
    in_db_read = threading.Event()
    release_db_read = threading.Event()
    acquired = threading.Event()

    def slow_load(entries, held):
        in_db_read.set()
        assert release_db_read.wait(5.0)
        return True

    def try_lock():
        with store._lock:
            acquired.set()

    monkeypatch.setattr(store, "_load_routing_rows_into", slow_load)
    loader = threading.Thread(target=store.list_sessions, daemon=True)
    loader.start()
    try:
        assert in_db_read.wait(5.0)
        probe = threading.Thread(target=try_lock, daemon=True)
        probe.start()
        assert acquired.wait(2.0), "SessionStore._lock was held across SQLite routing load"
        probe.join(2.0)
    finally:
        release_db_read.set()
        loader.join(5.0)


def test_cold_load_preserves_entry_written_concurrently_before_publish(tmp_path, monkeypatch):
    """If another thread inserts a route under ``SessionStore._lock`` while cold loading reads
    older DB rows outside the lock, publishing the cold load never overwrites the newer entry."""
    store = _make_store(tmp_path)
    in_db_read = threading.Event()
    release_db_read = threading.Event()
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", user_id="u1")
    key = "agent:main:telegram:dm:42"
    now = datetime.now(UTC)
    old_entry = SessionEntry(session_key=key, session_id="old-db-sid", created_at=now, updated_at=now, origin=source)
    new_entry = SessionEntry(session_key=key, session_id="new-concurrent-sid", created_at=now, updated_at=now, origin=source)

    def slow_load(entries, held):
        entries[key] = old_entry
        in_db_read.set()
        assert release_db_read.wait(5.0)
        return True

    monkeypatch.setattr(store, "_load_routing_rows_into", slow_load)
    loader = threading.Thread(target=store.lookup_by_session_key, args=(key,), daemon=True)
    loader.start()
    try:
        assert in_db_read.wait(5.0)
        with store._lock:
            store._entries[key] = new_entry
    finally:
        release_db_read.set()
        loader.join(5.0)

    assert store.peek_session_id(key) == "new-concurrent-sid"


def test_cold_load_does_not_resurrect_concurrently_retired_live_or_held_route(tmp_path, monkeypatch):
    """If ``retire_runtime_sessions`` removes a session while cold loading reads older rows
    outside ``SessionStore._lock``, cold publication must not resurrect either a live or held route."""
    store = _make_store(tmp_path)
    in_db_read = threading.Event()
    release_db_read = threading.Event()
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", user_id="u1")
    live_key = "agent:main:telegram:dm:42"
    held_key = "agent:main:unregistered_plugin:dm:99"
    now = datetime.now(UTC)
    live_entry = SessionEntry(session_key=live_key, session_id="retired-live-sid", created_at=now, updated_at=now, origin=source)
    held_row = {"session_key": held_key, "session_id": "retired-held-sid", "origin": {"platform": "unregistered_plugin"}}

    def slow_load(entries, held):
        entries[live_key] = live_entry
        held[held_key] = held_row
        in_db_read.set()
        assert release_db_read.wait(5.0)
        return True

    monkeypatch.setattr(store, "_load_routing_rows_into", slow_load)
    loader = threading.Thread(target=store.list_sessions, daemon=True)
    loader.start()
    try:
        assert in_db_read.wait(5.0)
        store.retire_runtime_sessions(["retired-live-sid", "retired-held-sid"])
    finally:
        release_db_read.set()
        loader.join(5.0)

    assert store.lookup_by_session_key(live_key) is None
    assert held_key not in (getattr(store, "_unparsed_routes", None) or {})


def test_reconcile_recovered_routing_does_not_resurrect_retired_db_only_routes(tmp_path, monkeypatch):
    """If ``retire_runtime_sessions`` runs while fallback reconciliation is reading recovered
    ``state.db`` rows outside ``SessionStore._lock``, neither live nor held DB-only rows are
    resurrected on publication."""
    import json
    from types import SimpleNamespace

    store = _make_store(tmp_path)
    store._loaded = True
    store._routing_db_loaded = False
    store._routing_fallback_baseline = {}

    in_db_read = threading.Event()
    release_db_read = threading.Event()
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", user_id="u1")
    live_key = "agent:main:telegram:dm:42"
    held_key = "agent:main:unregistered_plugin:dm:99"
    kept_held_key = "agent:main:unregistered_plugin:dm:100"
    now = datetime.now(UTC)
    live_entry = SessionEntry(session_key=live_key, session_id="retired-rec-live", created_at=now, updated_at=now, origin=source)
    held_dict = SessionEntry(session_key=held_key, session_id="retired-rec-held", created_at=now, updated_at=now, origin=source).to_dict()
    held_dict["origin"]["platform"] = "unregistered_plugin"
    kept_held_dict = SessionEntry(session_key=kept_held_key, session_id="kept-rec-held", created_at=now, updated_at=now, origin=source).to_dict()
    kept_held_dict["origin"]["platform"] = "unregistered_plugin"

    def slow_load_routing_entries(*, routing_scope=None):
        in_db_read.set()
        assert release_db_read.wait(5.0)
        return {
            live_key: json.dumps(live_entry.to_dict()),
            held_key: json.dumps(held_dict),
            kept_held_key: json.dumps(kept_held_dict),
        }

    fake_persistence = SimpleNamespace(routing=SimpleNamespace(load_routing_entries=slow_load_routing_entries))
    monkeypatch.setattr(SessionStore, "_routing_persistence", property(lambda _self: fake_persistence))
    reconciler = threading.Thread(target=store.list_sessions, daemon=True)
    reconciler.start()
    try:
        assert in_db_read.wait(5.0)
        store.retire_runtime_sessions(["retired-rec-live", "retired-rec-held"])
    finally:
        release_db_read.set()
        reconciler.join(5.0)

    assert store.lookup_by_session_key(live_key) is None
    held_routes = getattr(store, "_unparsed_routes", None) or {}
    assert held_key not in held_routes
    assert kept_held_key in held_routes


def test_mark_turn_active_and_set_prompt_pin_do_not_hold_lock_during_save(tmp_path, monkeypatch):
    """While ``mark_turn_active`` or ``set_prompt_pin`` is blocked inside ``_save_entry``,
    another thread can acquire ``SessionStore._lock`` immediately."""
    store = _make_store(tmp_path)
    store._loaded = True
    store._routing_db_loaded = True
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", user_id="u1")
    key = "agent:main:telegram:dm:42"
    now = datetime.now(UTC)
    store._entries[key] = SessionEntry(session_key=key, session_id="sid-hot", created_at=now, updated_at=now, origin=source)

    valid_pin = {"version": 1, "context_key": "k1", "context_prompt": "hello", "redact_pii": False}
    for op in (
        lambda: store.mark_turn_active(key),
        lambda: store.set_prompt_pin(key, valid_pin, expected_session_id="sid-hot"),
    ):
        in_save = threading.Event()
        release_save = threading.Event()
        acquired = threading.Event()

        def slow_save(*args, **kwargs):
            in_save.set()
            assert release_save.wait(5.0)
            return True

        def try_lock():
            with store._lock:
                acquired.set()

        monkeypatch.setattr(store, "_save_entry", slow_save)
        worker = threading.Thread(target=op, daemon=True)
        worker.start()
        try:
            assert in_save.wait(5.0)
            probe = threading.Thread(target=try_lock, daemon=True)
            probe.start()
            assert acquired.wait(2.0), "SessionStore._lock was held across _save_entry"
            probe.join(2.0)
        finally:
            release_save.set()
            worker.join(5.0)


def test_stale_turn_marker_candidate_cannot_overwrite_concurrent_route_replacement(tmp_path, monkeypatch):
    """If a route is replaced and persisted at a higher routing generation after
    ``mark_turn_active`` snapshots the old entry, the stale candidate is skipped by revision
    fencing and never overwrites the replacement row on disk."""
    from types import SimpleNamespace

    store = _make_store(tmp_path)
    store._loaded = True
    store._routing_db_loaded = True
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", user_id="u1")
    key = "agent:main:telegram:dm:42"
    now = datetime.now(UTC)
    store._entries[key] = SessionEntry(session_key=key, session_id="sid-old", created_at=now, updated_at=now, origin=source)

    upserts: list[str] = []
    fake_p = SimpleNamespace(
        routing=SimpleNamespace(
            upsert_routing_entry=lambda k, j, routing_scope=None: upserts.append(j),
            save_routing_entries=lambda *a, **k: None,
        )
    )
    monkeypatch.setattr(SessionStore, "_routing_persistence", property(lambda _self: fake_p))

    orig_save_entry = store._save_entry
    in_window = threading.Event()
    release_window = threading.Event()

    def paused_save_entry(*args, **kwargs):
        in_window.set()
        assert release_window.wait(5.0)
        return orig_save_entry(*args, **kwargs)

    monkeypatch.setattr(store, "_save_entry", paused_save_entry)
    result: list[str | None] = []
    worker = threading.Thread(target=lambda: result.append(store.mark_turn_active(key)), daemon=True)
    worker.start()
    try:
        assert in_window.wait(5.0)
        with store._lock:
            store._entries[key] = SessionEntry(session_key=key, session_id="sid-replacement", created_at=now, updated_at=now, origin=source)
            data = store._routing_data_locked()
            gen = store._next_routing_generation_locked()
        store._persist_routing_data(data, gen)
    finally:
        release_window.set()
        worker.join(5.0)

    assert result == [None]
    assert upserts == [], f"stale candidate overwrote replacement row: {upserts}"
    assert store.peek_session_id(key) == "sid-replacement"


def test_publish_external_route_fence_folds_cleanly_into_delayed_full_save(tmp_path, monkeypatch):
    """Publishing an external route stores valid JSON in the fast-persistence watermark so a
    delayed full-index save with an older snapshot generation folds in the authoritative route
    without raising JSONDecodeError."""
    import json
    from types import SimpleNamespace

    store = _make_store(tmp_path)
    store._loaded = True
    store._routing_db_loaded = True
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="42", user_id="u1")
    key = "agent:main:telegram:dm:42"
    now = datetime.now(UTC)
    old_entry = SessionEntry(session_key=key, session_id="sid-old", created_at=now, updated_at=now, origin=source)
    new_entry = SessionEntry(session_key=key, session_id="sid-external", created_at=now, updated_at=now, origin=source)
    store._entries[key] = old_entry

    saved_payloads: list[dict[str, str]] = []
    fake_p = SimpleNamespace(
        routing=SimpleNamespace(
            replace_routing_entries=lambda rows, routing_scope=None: (saved_payloads.append(dict(rows)), set())[1],
        )
    )
    monkeypatch.setattr(SessionStore, "_routing_persistence", property(lambda _self: fake_p))

    with store._lock:
        older_snapshot = store._routing_data_locked()
        older_gen = store._next_routing_generation_locked()

    store.publish_external_route(new_entry)
    store._persist_routing_data(older_snapshot, older_gen)

    assert len(saved_payloads) == 1
    assert json.loads(saved_payloads[0][key])["session_id"] == "sid-external"
