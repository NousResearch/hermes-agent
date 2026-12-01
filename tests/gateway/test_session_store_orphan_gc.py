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
    _raw(db, "UPDATE gateway_routing SET updated_at = ? WHERE session_key = ?", (updated_at, key))


def _raw(store, sql, params=()) -> None:
    """A second connection's write — the shape a sibling process leaves behind."""
    location = store_location(store.scope)
    assert location is not None  # the routing store exists: the upsert above used it
    with sqlite3.connect(location) as conn:
        conn.execute(sql, params)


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

    def test_gc_blip_at_the_profile_listing_skips_the_pass(self, tmp_path, monkeypatch):
        """A transient failure listing the profile tree must SKIP the pass, not proceed with zero
        siblings (w1-04): the keep verdict needs the whole tree, and GC on a blind day dooms every
        cross-profile live route the blip hid. A genuinely missing tree is the other answer — no
        profile tree, this store alone answers for every route — and must keep proceeding."""
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())
        proto = entry.to_dict()
        store.close_all_db_handles()
        _seed_route(store, "agent:main:local:dm:ghost", "gone", updated_at=1.0, proto=proto)
        restarted = _make_store(tmp_path, monkeypatch)
        restarted._ensure_loaded()
        # no profiles tree at all: a single-store install, this store answers for every route
        assert restarted.gc_orphan_routes(horizon_s=3600) == 1

        _seed_route(restarted, "agent:main:local:dm:ghost2", "gone2", updated_at=1.0, proto=proto)
        (tmp_path / "profiles").mkdir()  # a tree that exists but will not list
        from pathlib import Path
        real_iterdir = Path.iterdir

        def blip(self):
            if self == tmp_path / "profiles":
                raise PermissionError("simulated listing blip")
            return real_iterdir(self)

        monkeypatch.setattr(Path, "iterdir", blip)
        assert restarted.gc_orphan_routes(horizon_s=3600) == 0  # base: 1 — the blind pass GC'd
        durable = restarted._routing_persistence.routing.load_routing_entries(
            routing_scope=restarted._routing_scope())
        assert "agent:main:local:dm:ghost2" in durable  # base: deleted by the blip pass
        restarted.close_all_db_handles()

    def test_gc_scoped_pass_spares_the_sibling_scopes_same_key_orphan(self, tmp_path, monkeypatch):
        """Two routing scopes share the index and one session_key names both: live under this
        store's scope, an orphan under a sibling's (w1-02 end-to-end). This store's pass decides
        only its own scope: it must not delete the sibling's row (the sibling's pass owns that
        decision) and must not evict the key's live local entry on a foreign verdict — the next
        snapshot rewrite would then drop the durable live row through the missing memory."""
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())
        proto = entry.to_dict()
        key = entry.session_key
        store.close_all_db_handles()
        sibling = str(tmp_path / "profiles" / "other" / "sessions")
        # this scope's row for the key is the one get_or_create_session wrote: live, names a real
        # session row; only the sibling scope's row for the same key is the orphan
        db = store._routing_persistence
        db.routing.upsert_routing_entry(
            key, json.dumps({**proto, "session_key": key, "session_id": "ghost", "origin": None}),
            routing_scope=sibling)
        _raw(db, "UPDATE gateway_routing SET updated_at = 1.0 WHERE scope = ?", (sibling,))
        (tmp_path / "profiles" / "other").mkdir(parents=True)

        restarted = _make_store(tmp_path, monkeypatch)
        restarted._ensure_loaded()
        assert key in restarted._entries
        assert restarted.gc_orphan_routes(horizon_s=3600) == 0  # base: 1 — judged the sibling's row
        mine = restarted._routing_persistence.routing.load_routing_entries(
            routing_scope=restarted._routing_scope())
        assert key in restarted._entries  # base: popped on the foreign verdict
        other = restarted._routing_persistence.routing.load_routing_entries(routing_scope=sibling)
        assert json.loads(other[key])["session_id"] == "ghost"  # base: GC'd by the wrong store

        decided = restarted._routing_persistence.routing.gc_orphan_routing_entries(
            horizon_s=3600, routing_scope=sibling, live_session_ids=lambda _ids: set())
        assert decided.deleted_routes == ((sibling, key),)  # the delete carries its decided scope
        after = restarted._routing_persistence.routing.load_routing_entries(
            routing_scope=restarted._routing_scope())
        assert after == mine  # the sibling's pass left this store's live rows alone
        restarted.close_all_db_handles()

    def test_gc_evicts_only_the_scanned_identity_when_a_reroute_lands_after_the_delete(
            self, tmp_path, monkeypatch):
        """A fast-path upsert repoints a GC'd key while the pass is between its chunk delete and
        its in-memory eviction (w1-03 caller arm): the durable row and the entry now carry a fresh
        live route, and the eviction — licensed by the pass's own scanned identity — must leave
        them. The receipt still reports the row the delete actually affected."""
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())
        proto = entry.to_dict()
        store.close_all_db_handles()
        dying = "agent:main:local:dm:dying"
        _seed_route(store, dying, "gone", updated_at=1.0, proto=proto)
        (tmp_path / "profiles").mkdir()  # a real (empty) tree: the pass proceeds
        restarted = _make_store(tmp_path, monkeypatch)
        restarted._ensure_loaded()
        assert dying in restarted._entries
        db = restarted._routing_persistence
        real_gc = db.routing.gc_orphan_routing_entries
        fresh_json = json.dumps({**proto, "session_key": dying, "session_id": "fresh",
                                 "origin": None})

        def gc_then_reroute(**kwargs):
            outcome = real_gc(**kwargs)
            db.routing.upsert_routing_entry(dying, fresh_json,
                                            routing_scope=restarted._routing_scope())
            restarted._entries[dying] = restarted._routing_entry_from_json(dying, fresh_json)
            return outcome

        monkeypatch.setattr(db.routing, "gc_orphan_routing_entries", gc_then_reroute)
        assert restarted.gc_orphan_routes(horizon_s=3600) == 1  # the delete really did land
        assert restarted._entries[dying].session_id == "fresh"  # base: KeyError — the pop ate it
        durable = restarted._routing_persistence.routing.load_routing_entries(
            routing_scope=restarted._routing_scope())
        assert json.loads(durable[dying])["session_id"] == "fresh"
        restarted.close_all_db_handles()
