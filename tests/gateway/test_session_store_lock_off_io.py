"""Wave 2A: SessionStore._ensure_loaded() and hot read-only accessors never hold SessionStore._lock
across SQLite or filesystem I/O (and concurrent cold-load + write never clobbers newer entries)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import json
import threading

import pytest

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


class _FakeRouting:
    """A gateway_routing table in a dict: a whole-index replace deletes every key it does not name."""

    def __init__(self, rows=None, *, failing_loads=0):
        self.rows = dict(rows or {})
        self.failing_loads = failing_loads

    def load_routing_entries(self, *, routing_scope=""):
        if self.failing_loads:
            self.failing_loads -= 1
            raise OSError("transient routing read failure")
        return dict(self.rows)

    def upsert_routing_entry(self, session_key, entry_json, *, routing_scope=""):
        self.rows[session_key] = entry_json

    def replace_routing_entries(self, entries, *, routing_scope=""):
        self.rows = dict(entries)
        return set()

    def route_retired(self, session_key, entry_json):
        return False


def _fake_routing_store(monkeypatch, routing):
    from types import SimpleNamespace
    fake = SimpleNamespace(routing=routing)
    monkeypatch.setattr(SessionStore, "_routing_persistence", property(lambda _self: fake))


def _telegram_entry(chat_id: str, session_id: str) -> SessionEntry:
    source = SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, user_id="u1")
    now = datetime.now(UTC)
    return SessionEntry(session_key=f"agent:main:telegram:dm:{chat_id}", session_id=session_id,
                        created_at=now, updated_at=now, origin=source)


def test_turn_marker_survives_whole_index_save_of_another_session(tmp_path, monkeypatch):
    """``suspend_session`` on key B snapshots the index after ``mark_turn_active`` on key A took its
    revision but before A published, then saves after A returned: SQLite keeps A's token."""
    import json

    store = _make_store(tmp_path)
    store._loaded = True
    store._routing_db_loaded = True
    entry_a, entry_b = _telegram_entry("1", "sid-a"), _telegram_entry("2", "sid-b")
    store._entries = {entry_a.session_key: entry_a, entry_b.session_key: entry_b}
    routing = _FakeRouting({e.session_key: json.dumps(e.to_dict()) for e in (entry_a, entry_b)})
    _fake_routing_store(monkeypatch, routing)

    a_in_save, release_a = threading.Event(), threading.Event()
    b_snapshotted, release_b = threading.Event(), threading.Event()
    orig_save_entry, orig_persist = store._save_entry, store._persist_routing_data
    calls = []

    def paused_save_entry(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            a_in_save.set()
            assert release_a.wait(5.0)
        return orig_save_entry(*args, **kwargs)

    def paused_persist(data, generation):
        if threading.current_thread().name == "suspend-b":
            b_snapshotted.set()
            assert release_b.wait(5.0)
        return orig_persist(data, generation)

    monkeypatch.setattr(store, "_save_entry", paused_save_entry)
    monkeypatch.setattr(store, "_persist_routing_data", paused_persist)
    tokens: list = []
    marker = threading.Thread(target=lambda: tokens.append(store.mark_turn_active(entry_a.session_key)), daemon=True)
    suspender = threading.Thread(target=lambda: store.suspend_session(entry_b.session_key), name="suspend-b",
                                 daemon=True)
    marker.start()
    try:
        assert a_in_save.wait(5.0)
        suspender.start()
        assert b_snapshotted.wait(5.0)
        release_a.set()
        marker.join(5.0)
        assert not marker.is_alive()
    finally:
        release_a.set()
        release_b.set()
        marker.join(5.0)
        suspender.join(5.0)

    token = tokens[0]
    assert token is not None
    assert store._entries[entry_a.session_key].active_turn_token == token
    assert json.loads(routing.rows[entry_a.session_key])["active_turn_token"] == token
    assert json.loads(routing.rows[entry_b.session_key])["suspended"] is True


def test_fallback_cold_load_prune_keeps_db_only_routes(tmp_path, monkeypatch):
    """A transient routing read failure at boot loads the sessions.json fallback; pruning a stale entry
    from it must not replace state.db's index with that map, which deletes the DB-only routes."""
    import json

    store = _make_store(tmp_path)
    db_only, kept, stale = _telegram_entry("1", "sid-db"), _telegram_entry("2", "sid-kept"), _telegram_entry("3", "sid-ended")
    store._save_sessions_json({e.session_key: e.to_dict() for e in (kept, stale)})
    routing = _FakeRouting({db_only.session_key: json.dumps(db_only.to_dict())}, failing_loads=1)
    _fake_routing_store(monkeypatch, routing)

    def prune_stale(entries, held, **_kwargs):
        entries.pop(stale.session_key, None)
        return [stale.session_key], 0

    monkeypatch.setattr(store, "_prune_stale_entries_dict", prune_stale)
    store._ensure_loaded()
    assert set(routing.rows) == {db_only.session_key}
    mirror = json.loads((store.sessions_dir / "sessions.json").read_text())
    assert stale.session_key not in mirror and kept.session_key in mirror

    store._ensure_loaded()  # state.db answers now: the recovered rows are merged before any replace
    store._save_entries()
    assert set(routing.rows) == {db_only.session_key, kept.session_key}


def test_route_publication_never_waits_on_worker_io_locks(owner):
    """``publish_external_route`` (owner loop after reset/compress) and ``restore_api_session`` take only
    ``SessionStore._lock``: a worker stalled in I/O under the key's write stripe and ``_save_lock`` does
    not block them."""
    from gateway.session_api import bind_api_session, restore_api_session
    from tests.fixtures.storage_seed import seed_session

    seed_session(owner.persistence, "api-held", "api_server")
    ref = bind_api_session(owner, "api-held")
    store = owner.runner.session_store
    key = owner.sessions[ref.session_id].route
    published = SessionEntry.from_dict({**store._entries[key].to_dict(), "session_id": "reset-target"})
    owner.sessions.clear()
    with store._lock:
        store._entries.pop(key)

    holding, release = threading.Event(), threading.Event()

    def stalled_worker():
        with store._key_write_lock(key), store._save_lock:
            holding.set()
            release.wait(10.0)

    done: list[str] = []

    def publish():
        assert restore_api_session(owner, "api-held") == ref
        done.append("restored")
        store.publish_external_route(published)
        done.append("published")

    worker = threading.Thread(target=stalled_worker, daemon=True)
    worker.start()
    try:
        assert holding.wait(5.0)
        publisher = threading.Thread(target=publish, daemon=True)
        publisher.start()
        publisher.join(5.0)
        assert done == ["restored", "published"], "route publication waited on a worker I/O lock"
    finally:
        release.set()
        worker.join(5.0)
    assert store.peek_session_id(key) == "reset-target"
    assert store._key_persistence_fences[key][0] == store._key_revisions[key]


def test_retirements_in_persistent_fallback_mode_are_not_retained(tmp_path, monkeypatch):
    """With state.db routing unreadable for good, retirements outside a load or reconciliation pass
    are not kept: ``_retired_during_load`` would otherwise grow by every retired id."""
    store = _make_store(tmp_path)
    store._loaded = True
    store._routing_db_loaded = False
    store._routing_fallback_baseline = {}
    _fake_routing_store(monkeypatch, _FakeRouting(failing_loads=10_000))
    for i in range(1000):
        store.retire_runtime_sessions([f"retired-{i}"])
        if i % 100 == 0:
            store._ensure_loaded()  # a reconciliation pass that fails to read
    assert not (getattr(store, "_retired_during_load", None) or set())
    assert store._routing_db_loaded is False


def test_local_reset_during_turn_marker_write_keeps_new_route_stored(tmp_path, monkeypatch):
    """A local ``/new`` commits its route while ``mark_turn_active``'s UPSERT for the old route is still
    running: the late UPSERT must not leave state.db on the old session."""
    import json
    from types import SimpleNamespace

    store = _make_store(tmp_path)
    store._loaded = True
    store._routing_db_loaded = True
    monkeypatch.setattr(store, "_local_authority_epoch", 1, raising=False)
    now = datetime.now(UTC)
    source = SessionSource(platform=Platform.LOCAL, chat_id="L1", user_id="u1")
    key = "agent:main:local:dm:L1"
    store._entries[key] = SessionEntry(session_key=key, session_id="sid-old", created_at=now, updated_at=now,
                                       origin=source, platform=Platform.LOCAL)
    in_upsert, release_upsert = threading.Event(), threading.Event()

    class _PausedRouting(_FakeRouting):
        def upsert_routing_entry(self, session_key, entry_json, *, routing_scope=""):
            if not in_upsert.is_set():
                in_upsert.set()
                assert release_upsert.wait(5.0)
            super().upsert_routing_entry(session_key, entry_json, routing_scope=routing_scope)

    routing = _PausedRouting({key: json.dumps(store._entries[key].to_dict())})
    _fake_routing_store(monkeypatch, routing)

    def reset_target(*, epoch, parent_session_id, entry):  # the reset's own commit of the new route
        routing.rows[entry["session_key"]] = json.dumps(entry)

    handle = SimpleNamespace(bindings=SimpleNamespace(reset_target=reset_target),
                             scope=SimpleNamespace(hermes_home_key="home"))
    monkeypatch.setattr(store, "_persistence_for_key", lambda _key: handle)
    marker = threading.Thread(target=store.mark_turn_active, args=(key,), daemon=True)
    marker.start()
    try:
        assert in_upsert.wait(5.0)
        new_entry = store.reset_session(key)
    finally:
        release_upsert.set()
        marker.join(5.0)

    assert new_entry is not None and new_entry.session_id != "sid-old"
    assert store._entries[key].session_id == new_entry.session_id
    assert json.loads(routing.rows[key])["session_id"] == new_entry.session_id


def test_stop_during_routing_outage_survives_recovery_and_restart(tmp_path, monkeypatch):
    """``/stop`` while state.db routing reads fail writes only the mirror; once state.db answers, the
    reconciled suspension must reach state.db, or the next start brings the session back active."""
    import json

    entry = _telegram_entry("1", "sid-stopped")
    other = _telegram_entry("2", "sid-db-only")
    routing = _FakeRouting({e.session_key: json.dumps(e.to_dict()) for e in (entry, other)}, failing_loads=10**6)
    _fake_routing_store(monkeypatch, routing)
    store = _make_store(tmp_path)
    store._save_sessions_json({entry.session_key: entry.to_dict()})
    store._ensure_loaded()  # boot: routing read fails, the mirror loads
    assert store.suspend_session(entry.session_key)  # /stop during the outage
    assert json.loads(routing.rows[entry.session_key]).get("suspended") is not True

    routing.failing_loads = 0  # state.db recovers
    store._ensure_loaded()
    assert store._entries[entry.session_key].suspended is True
    assert json.loads(routing.rows[entry.session_key])["suspended"] is True
    assert other.session_key in routing.rows

    restarted = _make_store(tmp_path)
    restarted._ensure_loaded()
    assert restarted._entries[entry.session_key].suspended is True


def test_external_route_published_mid_replace_reaches_sqlite_and_mirror(tmp_path, monkeypatch):
    """A reset committed and published while a full save's replace runs is newer than that save:
    state.db and the sessions.json mirror both end on it."""
    import json

    store = _make_store(tmp_path)
    store._loaded = True
    store._routing_db_loaded = True
    old = _telegram_entry("1", "sid-old")
    new = SessionEntry.from_dict({**old.to_dict(), "session_id": "sid-reset"})
    store._entries[old.session_key] = old

    class _RacingRouting(_FakeRouting):
        def replace_routing_entries(self, entries, *, routing_scope=""):
            # The reset commits its row and publishes it while this replace is in flight; the
            # replace's stale snapshot then lands.
            self.rows[new.session_key] = json.dumps(new.to_dict())
            store.publish_external_route(new)
            return super().replace_routing_entries(entries, routing_scope=routing_scope)

    routing = _RacingRouting({old.session_key: json.dumps(old.to_dict())})
    _fake_routing_store(monkeypatch, routing)
    store._save_entries()

    assert store._entries[old.session_key].session_id == "sid-reset"
    assert json.loads(routing.rows[old.session_key])["session_id"] == "sid-reset"
    mirror = json.loads((store.sessions_dir / "sessions.json").read_text())
    assert mirror[old.session_key]["session_id"] == "sid-reset"


def test_external_route_published_mid_mirror_write_rewrites_mirror(tmp_path, monkeypatch):
    """A reset published while the first sessions.json mirror write runs is folded in and the
    mirror is rewritten: state.db and sessions.json both end on it, not the stale route."""
    import json

    store = _make_store(tmp_path)
    store._loaded = True
    store._routing_db_loaded = True
    old = _telegram_entry("1", "sid-old")
    new = SessionEntry.from_dict({**old.to_dict(), "session_id": "sid-reset"})
    store._entries[old.session_key] = old
    routing = _FakeRouting({old.session_key: json.dumps(old.to_dict())})
    _fake_routing_store(monkeypatch, routing)

    real_save = store._save_sessions_json
    calls = []

    def _racing_save(data):
        calls.append(data[old.session_key]["session_id"])
        if len(calls) == 1:  # the reset commits and publishes during the first mirror write
            routing.rows[new.session_key] = json.dumps(new.to_dict())
            store.publish_external_route(new)
        real_save(data)

    monkeypatch.setattr(store, "_save_sessions_json", _racing_save)
    store._save_entries()

    assert calls == ["sid-old", "sid-reset"]
    assert json.loads(routing.rows[old.session_key])["session_id"] == "sid-reset"
    mirror = json.loads((store.sessions_dir / "sessions.json").read_text())
    assert mirror[old.session_key]["session_id"] == "sid-reset"


def test_failed_fence_write_back_is_not_counted_as_saved_and_is_retried(tmp_path, monkeypatch):
    """A route published mid-replace whose write-back UPSERT fails is still owed to state.db: the
    save reports failure, keeps the fence, writes the mirror (even with mirror writes off), and the
    next ``_ensure_loaded`` writes the route to state.db."""
    import json

    store = _make_store(tmp_path)
    store._loaded = True
    store._routing_db_loaded = True
    store._write_sessions_json = False
    old = _telegram_entry("1", "sid-old")
    new = SessionEntry.from_dict({**old.to_dict(), "session_id": "sid-reset"})
    store._entries[old.session_key] = old

    class _FlakyRouting(_FakeRouting):
        failing_upserts = 1

        def replace_routing_entries(self, entries, *, routing_scope=""):
            if store._entries[old.session_key] is old:
                store.publish_external_route(new)  # its own commit failed to land in this test
            return super().replace_routing_entries(entries, routing_scope=routing_scope)

        def upsert_routing_entry(self, session_key, entry_json, *, routing_scope=""):
            if self.failing_upserts:
                self.failing_upserts -= 1
                raise OSError("disk I/O error")
            super().upsert_routing_entry(session_key, entry_json, routing_scope=routing_scope)

    routing = _FlakyRouting({old.session_key: json.dumps(old.to_dict())})
    _fake_routing_store(monkeypatch, routing)
    with store._lock:
        data, generation = store._snapshot_routing_locked()
    assert store._persist_routing_data(data, generation) is False

    assert json.loads(routing.rows[old.session_key])["session_id"] == "sid-old"
    assert store._routing_db_sync_pending is True
    assert json.loads(store._key_persistence_fences[old.session_key][1])["session_id"] == "sid-reset"
    mirror = json.loads((store.sessions_dir / "sessions.json").read_text())
    assert mirror[old.session_key]["session_id"] == "sid-reset"

    store._ensure_loaded()  # within the retry spacing: nothing yet
    assert json.loads(routing.rows[old.session_key])["session_id"] == "sid-old"
    store._routing_db_retry_at = 0.0
    store._ensure_loaded()
    assert json.loads(routing.rows[old.session_key])["session_id"] == "sid-reset"
    assert store._routing_db_sync_pending is False


def test_failed_recovery_save_of_a_stop_is_retried(tmp_path, monkeypatch):
    """state.db answers reads again but the write of the reconciled ``/stop`` fails: a later load
    check retries it, so the next start does not bring the session back active."""
    _assert_failed_recovery_save_retried(tmp_path, monkeypatch, locked=False)


def test_failed_recovery_save_of_a_stop_is_retried_by_the_locked_load_path(tmp_path, monkeypatch):
    _assert_failed_recovery_save_retried(tmp_path, monkeypatch, locked=True)


def _assert_failed_recovery_save_retried(tmp_path, monkeypatch, *, locked: bool) -> None:
    import json

    class _FailingReplace(_FakeRouting):
        failing_replaces = 1

        def replace_routing_entries(self, entries, *, routing_scope=""):
            if self.failing_replaces:
                self.failing_replaces -= 1
                raise OSError("disk I/O error")
            return super().replace_routing_entries(entries, routing_scope=routing_scope)

    entry = _telegram_entry("1", "sid-stopped")
    routing = _FailingReplace({entry.session_key: json.dumps(entry.to_dict())}, failing_loads=10**6)
    _fake_routing_store(monkeypatch, routing)
    store = _make_store(tmp_path)
    store._save_sessions_json({entry.session_key: entry.to_dict()})
    store._ensure_loaded()  # boot: routing read fails, the mirror loads
    assert store.suspend_session(entry.session_key)

    routing.failing_loads = 0  # reads recover; the reconciled write fails once
    store._ensure_loaded()
    assert store._routing_db_loaded is True
    assert json.loads(routing.rows[entry.session_key]).get("suspended") is not True
    assert store._routing_db_sync_pending is True

    store._routing_db_retry_at = 0.0
    if locked:
        with store._lock:
            store._ensure_loaded_locked()
    else:
        store._ensure_loaded()
    assert json.loads(routing.rows[entry.session_key])["suspended"] is True
    assert store._routing_db_sync_pending is False



def test_route_mutations_do_no_storage_io_under_the_session_store_lock(tmp_path, monkeypatch):
    """Each route mutation holds ``SessionStore._lock`` for in-memory work only: with nothing
    allowlisted, any state.db read or write under it raises (``persistence.core.io_guard``)."""
    from persistence.core import io_guard

    store = _make_store(tmp_path)
    assert store.persistence is not None
    keys = [store.get_or_create_session(
        SessionSource(platform=Platform.TELEGRAM, chat_id=chat, user_id="u1", chat_type="dm")).session_key
        for chat in ("1", "2", "3")]
    removed_sid = store.peek_session_id(keys[1])
    monkeypatch.setattr(io_guard, "_mode", "raise")
    monkeypatch.setattr(io_guard, "allowlist", frozenset)

    store.set_model_override(keys[0], {"model": "m1", "provider": "openai"})
    reset = store.reset_session(keys[0])
    switched = store.switch_session(keys[0], "sid-target")
    assert reset is not None and switched is not None
    assert store.restore_route(reset, expected_session_id="sid-target")
    assert store.adopt_compression_child(keys[0], reset.session_id, "sid-child")
    assert store.release_route(keys[0], "sid-child")
    assert store.remove_by_session_id(removed_sid) == 1
    assert store.rekey_profile_routing("main", "renamed") == 1
    assert store.purge_profile_routing("renamed") == 1
    assert store.list_sessions() == []


def _expect_gone(key):
    def check(rows, store):
        assert key not in rows and key not in store._entries
    return check


def _expect_sid(key, sid=None):
    def check(rows, store):
        live = store._entries[key].session_id
        assert live != "sid-old" and (sid is None or live == sid)
        assert json.loads(rows[key])["session_id"] == live
    return check


def _expect_override(rows, store):
    key = _telegram_entry("1", "sid-old").session_key
    assert store._entries[key].model_override["model"] == "m2"
    assert json.loads(rows[key])["model_override"]["model"] == "m2"


def _expect_rekeyed(rows, store):
    old = _telegram_entry("1", "sid-old").session_key
    new = old.replace("agent:main:", "agent:renamed:")
    _expect_gone(old)(rows, store)
    assert json.loads(rows[new])["session_id"] == store._entries[new].session_id == "sid-old"


def _expect_resume_pending(rows, store):
    stored = json.loads(rows[_KEY])
    assert store._entries[_KEY].resume_pending is stored["resume_pending"] is True
    assert stored["active_turn_token"] is None


def _idle_since(store, *, days):
    store._entries[_KEY].updated_at = datetime.now() - timedelta(days=days)


def _mark_turn(store):
    store._entries[_KEY].active_turn_token = "crash-left"
    store._entries[_KEY].active_turn_started_at = datetime.now(UTC)


_KEY = "agent:main:telegram:dm:1"
_ROUTE_MUTATIONS = {
    "release_route": (lambda s: s.release_route(_KEY, "sid-old"), _expect_gone(_KEY)),
    "remove_by_session_id": (lambda s: s.remove_by_session_id("sid-old"), _expect_gone(_KEY)),
    "purge_profile_routing": (lambda s: s.purge_profile_routing("main"), _expect_gone(_KEY)),
    "rekey_profile_routing": (lambda s: s.rekey_profile_routing("main", "renamed"), _expect_rekeyed),
    "reset_session": (lambda s: s.reset_session(_KEY), _expect_sid(_KEY)),
    "switch_session": (lambda s: s.switch_session(_KEY, "sid-target"), _expect_sid(_KEY, "sid-target")),
    "restore_route": (lambda s: s.restore_route(
        SessionEntry.from_dict({**s._entries[_KEY].to_dict(), "session_id": "sid-restored"}),
        expected_session_id="sid-old"), _expect_sid(_KEY, "sid-restored")),
    "adopt_compression_child": (lambda s: s.adopt_compression_child(_KEY, "sid-old", "sid-child"),
                                _expect_sid(_KEY, "sid-child")),
    "set_model_override": (lambda s: s.set_model_override(_KEY, {"model": "m2", "provider": "openai"}),
                           _expect_override),
    "prune_old_entries": (lambda s: (_idle_since(s, days=30), s.prune_old_entries(7)), _expect_gone(_KEY)),
    "advance_compression_session": (lambda s: s.advance_compression_session(_KEY, "sid-old", "sid-child"),
                                    _expect_sid(_KEY, "sid-child")),
    "_publish_transcript_reroute": (lambda s: s._publish_transcript_reroute("sid-old", "sid-child"),
                                    _expect_sid(_KEY, "sid-child")),
    "recover_interrupted_turns": (lambda s: (_mark_turn(s), s.recover_interrupted_turns()), _expect_resume_pending),
}


def _store_with_old_route(tmp_path, monkeypatch, routing_cls=None):
    store = _make_store(tmp_path)
    store._loaded = True
    store._routing_db_loaded = True
    old = _telegram_entry("1", "sid-old")
    store._entries = {old.session_key: old}
    routing = (routing_cls or _FakeRouting)({old.session_key: json.dumps(old.to_dict())})
    _fake_routing_store(monkeypatch, routing)
    return store, routing


class _SignallingLock:
    """``_save_lock`` stand-in that reports when the thread named ``mutator`` starts waiting on it."""

    def __init__(self):
        self._inner, self.mutator_waiting = threading.Lock(), threading.Event()

    def __enter__(self):
        if threading.current_thread().name == "mutator":
            self.mutator_waiting.set()
        self._inner.acquire()
        return self

    def __exit__(self, *exc):
        self._inner.release()


@pytest.mark.parametrize("name", sorted(_ROUTE_MUTATIONS))
def test_route_mutation_waits_for_an_in_flight_upsert_off_the_lock_and_wins(name, tmp_path, monkeypatch):
    """A fast UPSERT of the old route is mid-write when the mutation runs: the mutation waits for
    the write with ``SessionStore._lock`` released, then lands over it (no resurrected route)."""
    in_upsert, release_upsert = threading.Event(), threading.Event()

    class _PausedRouting(_FakeRouting):
        def upsert_routing_entry(self, session_key, entry_json, *, routing_scope=""):
            if threading.current_thread().name == "stale" and not in_upsert.is_set():
                in_upsert.set()
                assert release_upsert.wait(5.0)
            super().upsert_routing_entry(session_key, entry_json, routing_scope=routing_scope)

    store, routing = _store_with_old_route(tmp_path, monkeypatch, _PausedRouting)
    store._save_lock = save_lock = _SignallingLock()
    mutate, check = _ROUTE_MUTATIONS[name]
    stale = threading.Thread(target=store.update_session, args=(_KEY,), name="stale", daemon=True)
    mutator = threading.Thread(target=mutate, args=(store,), name="mutator", daemon=True)
    stale.start()
    try:
        assert in_upsert.wait(5.0)
        mutator.start()
        assert save_lock.mutator_waiting.wait(5.0)
        assert store._lock.acquire(timeout=2.0), f"{name} held SessionStore._lock while waiting to persist"
        store._lock.release()
    finally:
        release_upsert.set()
        stale.join(5.0)
        mutator.join(5.0)
    assert not stale.is_alive() and not mutator.is_alive()
    check(routing.rows, store)


@pytest.mark.parametrize("name", sorted(_ROUTE_MUTATIONS))
def test_a_fast_save_numbered_before_a_route_mutation_never_lands_over_it(name, tmp_path, monkeypatch):
    """A fast save of the old route took its revision before the mutation and reaches storage only
    after the mutation persisted: the revision fence skips it, so the old route never comes back."""
    paused, release = threading.Event(), threading.Event()
    store, routing = _store_with_old_route(tmp_path, monkeypatch)
    fake = SessionStore._routing_persistence.fget(store)

    def _routing_persistence(_self):
        if threading.current_thread().name == "stale" and not paused.is_set():
            paused.set()
            assert release.wait(5.0)
        return fake

    monkeypatch.setattr(SessionStore, "_routing_persistence", property(_routing_persistence))
    mutate, check = _ROUTE_MUTATIONS[name]
    stale = threading.Thread(target=store.update_session, args=(_KEY,), name="stale", daemon=True)
    stale.start()
    try:
        assert paused.wait(5.0)
        mutate(store)
    finally:
        release.set()
        stale.join(5.0)
    assert not stale.is_alive()
    check(routing.rows, store)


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
    legacy = SessionEntry(session_key=store._legacy_slack_session_key(scoped), session_id="sid-old",
                          created_at=datetime.now(UTC), updated_at=datetime.now(UTC),
                          origin=_dm(Platform.SLACK, chat_id="D1"), platform=Platform.SLACK, chat_type="dm")
    store._loaded = store._routing_db_loaded = True
    store._entries = {legacy.session_key: legacy}
    routing = _FakeRouting({legacy.session_key: json.dumps(legacy.to_dict())})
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
    stale = threading.Thread(target=store.update_session, args=(legacy.session_key,), name="stale", daemon=True)
    stale.start()
    try:
        assert paused.wait(5.0)
        store._adopt_legacy_slack_entry(scoped, key)
    finally:
        release.set()
        stale.join(5.0)
    assert not stale.is_alive()
    assert legacy.session_key not in routing.rows and legacy.session_key not in store._entries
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
    from types import SimpleNamespace

    from gateway.session_bot import release_superseded_bot_chat

    store, (entry,) = _seeded_cold_store(tmp_path, _dm())
    guarded = _GuardedLineage(SimpleNamespace(title="Bot Chat", created_source="gui", source="telegram"))
    release_superseded_bot_chat(SimpleNamespace(lineage=guarded, sessions=guarded), store,
                                entry.session_key, entry.session_id)
    assert store.peek_session_id(entry.session_key) == entry.session_id


@pytest.mark.asyncio
async def test_crash_left_reply_ledger_loads_the_index_off_the_lock(tmp_path, raise_on_any_locked_io):
    from types import SimpleNamespace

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
    from types import SimpleNamespace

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
