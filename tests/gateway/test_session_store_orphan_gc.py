"""End-to-end orphan GC on the ``SessionStore``: ``gc_orphan_routes`` across real sibling stores.

The routing index lives in the launch home while each profile keeps its own session rows, so a
route this store cannot resolve is only dead once every sibling profile store under the launch
root also lacks the row — and a route that IS resolvable in a sibling (a multiplexed profile's
``local`` conversation, the incident's 20,302-family shapes) must survive the pass untouched.
Dropped routes must also leave the in-memory index and the sessions.json mirror, or the next
snapshot rewrite or legacy import resurrects them. The resurrection arms (w3-10, w2-10) close
in a FRESH INTERPRETER — three stores read back over a process boundary — because the incident
class is crash-and-reimport across processes, and an in-process assert cannot observe it.
"""
from __future__ import annotations

import json
import logging

import pytest

from gateway.config import Platform
from gateway.session import SessionSource
from persistence import SessionId
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from tests.helpers.routing import conn
from tests.helpers.durable import (
    ChunkInterrupt,
    ChunkTimeout,
    add_to_mirror,
    fresh_process_read_back,
    make_store as _make_store,
    seed_route as _seed_route,
)


def _source(user_id: str = "user-1") -> SessionSource:
    return SessionSource(platform=Platform.LOCAL, chat_id="cli", chat_name="CLI",
                         chat_type="dm", user_id=user_id)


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
        add_to_mirror(tmp_path / "sessions", "agent:main:local:dm:ghost", "gone", proto)
        sessions_json = tmp_path / "sessions" / "sessions.json"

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
        with conn(db) as raw:
            raw.execute("UPDATE gateway_routing SET updated_at = 1.0 WHERE scope = ?", (sibling,))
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
            horizon_s=3600, routing_scope=sibling, live_session_ids=lambda _ids: (set(), set()))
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

    def test_completed_gc_keeps_the_ghost_out_of_a_fresh_process_three_stores(
            self, tmp_path, monkeypatch, caplog):
        """(w3-10 arm a) A COMPLETED pass must survive the next boot in all three stores.
        The claim is checked at two fresh-process moments, because the boot itself is a
        second retirement path (the import refuses marker-named routes and its save strips
        the mirror under the still-held fences): first a NO-LOAD read of exactly what the
        pass left on disk — the strip fires at pass return, every reader sees a clean
        mirror without a repair happening behind its back — then the full production boot:
        memory, DB and mirror all reject the ghost one process later. The pass's own INFO
        receipt counts what it dropped (w1-11's visibility half rides on the same call)."""
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())
        proto = entry.to_dict()
        store.close_all_db_handles()
        ghost = "agent:main:local:dm:ghost"
        _seed_route(store, ghost, "gone", updated_at=1.0, proto=proto)
        add_to_mirror(tmp_path / "sessions", ghost, "gone", proto)
        restarted = _make_store(tmp_path, monkeypatch)
        restarted._ensure_loaded()
        assert ghost in restarted._entries  # the pre-strip shape: the load publishes it
        caplog.set_level(logging.INFO, logger="gateway.session")
        assert restarted.gc_orphan_routes(horizon_s=3600) == 1
        assert any("dropped 1 dead route(s) of 1 candidates" in r.getMessage()
                   for r in caplog.records)
        restarted.close_all_db_handles()

        # Attribution read BEFORE any boot (load=False): the mirror as the COMPLETED PASS
        # itself left it. Checked only after a boot, the load's own refusal-save would
        # strip the mirror even if the pass never called strip_retired_mirror_routes —
        # the boot would repair the pass's omission and the claim would be recorder-only.
        left = fresh_process_read_back(tmp_path, tmp_path / "sessions", load=False,
                                       routing_scope=restarted._routing_scope())
        expected = {entry.session_key: entry.session_id}
        assert left["mirror"] == expected  # the pass's own strip, not a later boot's
        assert left["db"] == expected

        out = fresh_process_read_back(tmp_path, tmp_path / "sessions",
                                      routing_scope=restarted._routing_scope())
        assert out["memory_after_load"] == expected  # the import no longer resurrects
        assert out["db"] == expected
        assert out["mirror"] == expected

    def test_interrupted_pass_then_a_fresh_process_rewrite_keeps_ghosts_out(
            self, tmp_path, monkeypatch):
        """(w3-10 arm b) The crash shape: chunk 1 commits, chunk 2 dies — the strip never
        ran, so the mirror still lists BOTH ghosts and the deleted one is one rewrite away
        from coming back young. The marker inside the committed chunk's own transaction
        makes the fresh process's legacy import refuse it, and the snapshot rewrite then
        persists that refusal: memory, DB and mirror hold only the live route plus the row
        the dead pass never reached."""
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())
        proto = entry.to_dict()
        store.close_all_db_handles()
        g1, g2 = "agent:main:local:dm:g1", "agent:main:local:dm:g2"
        _seed_route(store, g1, "ghost-1", updated_at=1.0, proto=proto)
        _seed_route(store, g2, "ghost-2", updated_at=1.0, proto=proto)
        add_to_mirror(tmp_path / "sessions", g1, "ghost-1", proto)
        add_to_mirror(tmp_path / "sessions", g2, "ghost-2", proto)
        restarted = _make_store(tmp_path, monkeypatch)
        restarted._ensure_loaded()
        with ChunkInterrupt(restarted._routing_persistence, fail_nth=2):
            with pytest.raises(ChunkTimeout):
                restarted.gc_orphan_routes(horizon_s=3600, batch_rows=1)
        restarted.close_all_db_handles()

        out = fresh_process_read_back(tmp_path, tmp_path / "sessions", rewrite=True,
                                      routing_scope=restarted._routing_scope())
        assert g1 not in out["memory_after_load"]  # import refused by the chunk marker
        expected = {entry.session_key: entry.session_id, g2: "ghost-2"}
        assert out["memory"] == expected
        assert out["db"] == expected
        assert out["mirror"] == expected

    def test_gc_converges_in_the_next_process_after_an_interrupted_pass(
            self, tmp_path, monkeypatch):
        """(w2-10 e2e arm) 600 stale ghosts at the shipped batch size; a pass dies on chunk
        3. Convergence is the NEXT process's job, and it is a three-store claim. The fresh
        load refuses the 400 committed deletes on their own chunk markers (the import skips
        them and the save that refusal triggers strips the mirror while the fence still
        holds). The never-committed remainder comes back as legacy-import entries, and both
        settle shapes are correct and observed across runs: either the refusal-save persists
        their session rows (they are live — the pass keeps them), or they never become
        sessions at all (the pass drops them, receipt 200). What may NEVER happen is half a
        story: the extra pass no-ops, the tombstoned 400 stay absent from memory, DB and
        mirror, and the three stores agree either way — a repeat is a no-op, not a
        resurrection."""
        store = _make_store(tmp_path, monkeypatch)
        entry = store.get_or_create_session(_source())
        proto = entry.to_dict()
        store.close_all_db_handles()
        keys = [f"agent:main:local:dm:g{i}" for i in range(600)]
        for i, key in enumerate(keys):
            _seed_route(store, key, f"ghost-{i}", updated_at=1.0, proto=proto)
            add_to_mirror(tmp_path / "sessions", key, f"ghost-{i}", proto)
        restarted = _make_store(tmp_path, monkeypatch)
        restarted._ensure_loaded()
        with ChunkInterrupt(restarted._routing_persistence, fail_nth=3):
            with pytest.raises(ChunkTimeout):
                restarted.gc_orphan_routes(horizon_s=3600, batch_rows=200)
        restarted.close_all_db_handles()

        out = fresh_process_read_back(tmp_path, tmp_path / "sessions", gc_passes=2,
                                      horizon_s=3600, routing_scope=restarted._routing_scope())
        expected = {entry.session_key: entry.session_id}
        survivors = {k: f"ghost-{i}" for i, k in enumerate(keys[400:], start=400)}
        assert out["memory_after_load"] == {**expected, **survivors}
        first, second = out["gc_passes"]
        assert second == 0  # converged: a repeat pass is a no-op
        if first == 0:
            settled = {**expected, **survivors}  # remainder persisted as live sessions
        else:
            assert first == 200  # remainder never became sessions: dropped as orphans
            settled = expected
        assert out["memory"] == settled
        assert out["db"] == settled
        assert out["mirror"] == settled
