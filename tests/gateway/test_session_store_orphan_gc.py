"""End-to-end orphan GC on the ``SessionStore``: ``gc_orphan_routes`` across real sibling stores.

The routing index lives in the launch home while each profile keeps its own session rows, so a
route this store cannot resolve is only dead once every sibling profile store under the launch
root also lacks the row — and a route that IS resolvable in a sibling (a multiplexed profile's
``local`` conversation, the incident's 20,302-family shapes) must survive the pass untouched.
Dropped routes must also leave the in-memory index and the sessions.json mirror, or the next
snapshot rewrite or legacy import resurrects them.
"""
from __future__ import annotations

import json
import sqlite3

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore
from persistence import SessionId
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope, store_location


def _source(user_id: str = "user-1") -> SessionSource:
    return SessionSource(platform=Platform.LOCAL, chat_id="cli", chat_name="CLI",
                         chat_type="dm", user_id=user_id)


def _make_store(tmp_path, monkeypatch) -> SessionStore:
    import hermes_constants

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: tmp_path)
    return SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())


def _seed_route(store, key: str, session_id: str, *, updated_at: float, proto: dict) -> None:
    # A full SessionEntry dict (from_dict requires created_at et al.), so the loader publishes the
    # route and the GC pass has an in-memory entry to evict.
    db = store._routing_persistence
    db.routing.upsert_routing_entry(
        key, json.dumps({**proto, "session_key": key, "session_id": session_id, "origin": None}),
        routing_scope=store._routing_scope())
    location = store_location(db.scope)
    assert location is not None  # the routing store exists: the upsert above used it
    with sqlite3.connect(location) as conn:
        conn.execute("UPDATE gateway_routing SET updated_at = ? WHERE session_key = ?",
                     (updated_at, key))


class TestSessionStoreOrphanGc:
    def test_gc_drops_dead_keeps_live_and_keeps_sibling_profile_routes(self, tmp_path, monkeypatch):
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())  # live route + live session row
        proto = entry.to_dict()
        store.close_all_db_handles()

        # A sibling profile store holding "in-other": the route below names it but the routing
        # store has no such row — only the cross-store probe knows the difference.
        (tmp_path / "profiles" / "other").mkdir(parents=True)
        with open_persistence(profile_scope(home=tmp_path / "profiles" / "other")) as other:
            other.sessions.create(NewSession(session_id=SessionId("in-other"), source="local"))

        _seed_route(store, "agent:main:local:dm:ghost", "gone", updated_at=1.0, proto=proto)
        _seed_route(store, "agent:other:local:dm:keep", "in-other", updated_at=1.0, proto=proto)
        _seed_route(store, "agent:main:local:dm:young", "recently-gone", updated_at=9e12,
                    proto=proto)
        sessions_json = tmp_path / "sessions" / "sessions.json"
        mirror = json.loads(sessions_json.read_text(encoding="utf-8"))
        mirror["agent:main:local:dm:ghost"] = {
            **proto, "session_key": "agent:main:local:dm:ghost", "session_id": "gone"}
        sessions_json.write_text(json.dumps(mirror), encoding="utf-8")

        restarted = _make_store(tmp_path, monkeypatch)
        restarted._ensure_loaded()
        assert "agent:main:local:dm:ghost" in restarted._entries
        deleted = restarted.gc_orphan_routes(horizon_s=3600)

        assert deleted == 1
        live_key = entry.session_key
        durable = restarted._routing_persistence.routing.load_routing_entries(
            routing_scope=restarted._routing_scope())
        assert "agent:main:local:dm:ghost" not in durable
        assert durable["agent:main:local:dm:young"]  # age gate: no fence, young -> kept
        assert durable["agent:other:local:dm:keep"]  # sibling store holds the row -> kept
        assert durable[live_key]
        assert "agent:main:local:dm:ghost" not in restarted._entries  # memory evicted
        assert live_key in restarted._entries
        after = json.loads(sessions_json.read_text(encoding="utf-8"))
        assert "agent:main:local:dm:ghost" not in after  # mirror stripped (no resurrection)
        assert after[live_key]["session_id"] == entry.session_id  # rest of the mirror intact
        restarted.close_all_db_handles()

    def test_gc_without_a_store_is_a_noop(self, tmp_path, monkeypatch):
        store = _make_store(tmp_path, monkeypatch)
        store.get_or_create_session(_source())
        store._db = None  # pin: no durable store handle
        assert store.gc_orphan_routes(horizon_s=0) == 0
