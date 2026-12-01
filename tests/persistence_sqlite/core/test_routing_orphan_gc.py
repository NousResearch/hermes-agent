"""Orphan GC of ``gateway_routing`` (``gc_orphan_routing_entries``).

Rows whose entry names a session id no store on the volume holds a row for persist forever
otherwise: prune paths only sweep routes of rows they themselves delete, and the snapshot
rewrite re-persists every in-memory entry — measured 20,302 of 26,939 rows orphaned on a
production store on 2026-11-28. These cases pin the GC's keeps (live rows, caller-declared
cross-profile liveness, young rows without a fence, skipped namespaces) and its drops
(provable orphans at any age under a route fence; unmarked ones only past the horizon), and
the batching that keeps every delete transaction far below the writer-mutex patience. The
watcher's success-only lease rides at the bottom: it is the GC pass's scheduler, and this is
the suite the pass ships with.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from types import SimpleNamespace

import pytest

from persistence import SessionId
from persistence.conversation.sessions import NewSession
from persistence.sqlite.gateway._routes import route_fence_key
from persistence_assembly import open_persistence, profile_scope
from tests.helpers.routing import conn, entry_json, read_rows, seed, sessions

TS_OLD = 1699999980.0  # decades old next to the test clock: past every horizon used here


@pytest.fixture
def store(tmp_path):
    handle = open_persistence(profile_scope(home=tmp_path), eager=True)
    yield handle
    handle.close()


@pytest.fixture
def store_b(tmp_path):
    # A sibling profile store: its own state.db file, the shape of profiles/<name>/state.db.
    handle = open_persistence(profile_scope(home=tmp_path / "b"), eager=True)
    yield handle
    handle.close()


def test_gc_drops_orphans_and_keeps_live_and_unnameable(store):
    """The core fixture: session rows + routing entries incl. orphans via the store API, run GC,
    orphans gone, live kept. Entries naming no session id are not the GC's to take."""
    sessions(store, "live")
    store.routing.upsert_routing_entry("k-live", entry_json("live"))
    store.routing.upsert_routing_entry("k-orphan", entry_json("ghost"))
    store.routing.upsert_routing_entry("k-array", "[1,2]")
    store.routing.upsert_routing_entry("k-null", '{"session_id": null}')
    store.routing.upsert_routing_entry("k-number", '{"session_id": 7}')

    outcome = store.routing.gc_orphan_routing_entries(horizon_s=0)

    assert outcome.deleted == 1
    assert outcome.deleted_routes == (("", "k-orphan"),)
    left = store.routing.load_routing_entries()
    assert set(left) == {"k-live", "k-array", "k-null", "k-number"}


def test_gc_age_gates_unmarked_candidates_and_deletes_a_fenced_row_at_any_age(store):
    seed(store, [("one", "agent:one:a:old", entry_json("gone-old"), TS_OLD),
                 ("one", "agent:one:a:young", entry_json("gone-young"), time.time())])
    # A live fence over a freshly (directly) seeded row: the fence proves the retirement, so the
    # age gate must not protect it. (``fence_retired_routes`` also drops existing matches, hence
    # fencing first and seeding the row after.)
    store.routing.fence_retired_routes(["drop"], namespace="one")
    seed(store, [("one", "agent:one:a:drop", entry_json("drop"), time.time())])

    outcome = store.routing.gc_orphan_routing_entries(horizon_s=3600)

    assert outcome.deleted == 2 and outcome.kept_recent == 1
    assert [(scope, key, text) for scope, key, text, _ts in read_rows(store)] == [
        ("one", "agent:one:a:young", entry_json("gone-young"))]


def test_gc_respects_the_probe_answer_and_skip_namespaces(store):
    store.routing.upsert_routing_entry("agent:zap:local:dm:a", entry_json("zap-session"))
    store.routing.upsert_routing_entry("agent:clankville:local:dm:a", entry_json("cville-session"))
    store.routing.upsert_routing_entry("agent:main:local:dm:a", entry_json("dead-session"))

    outcome = store.routing.gc_orphan_routing_entries(
        horizon_s=0, live_session_ids=lambda _ids: {"cville-session"}, skip_namespaces={"zap"})

    assert outcome.deleted == 1 and outcome.deleted_routes == (("", "agent:main:local:dm:a"),)
    assert outcome.kept_live == 1 and outcome.kept_namespace == 1
    assert set(store.routing.load_routing_entries()) == {
        "agent:zap:local:dm:a", "agent:clankville:local:dm:a"}


def test_gc_pair_probe_adds_its_unresolved_namespaces_to_the_skip_set(store):
    """The probe answers ``(live_ids, unresolved_namespaces)`` and the repository unions them
    at the keep arm (w1-05): a caller-declared and a probe-discovered namespace protect alike,
    a pair-resolved id keeps its route, and only what neither answer covers drops. The ordering
    contract on a shared mutable dies with this shape — ``skip_namespaces`` is pure input.
    """
    store.routing.upsert_routing_entry("agent:zap:local:dm:a", entry_json("s-zap"))
    store.routing.upsert_routing_entry("agent:zap2:local:dm:a", entry_json("s-zap2"))
    store.routing.upsert_routing_entry("agent:clank:local:dm:a", entry_json("s-live"))
    store.routing.upsert_routing_entry("agent:main:local:dm:a", entry_json("s-dead"))

    outcome = store.routing.gc_orphan_routing_entries(
        horizon_s=0, skip_namespaces={"zap"},
        live_session_ids=lambda _ids: ({"s-live"}, {"zap2"}))

    assert (outcome.kept_live, outcome.kept_namespace) == (1, 2)
    assert outcome.deleted_routes == (("", "agent:main:local:dm:a"),)
    assert set(store.routing.load_routing_entries()) == {
        "agent:zap:local:dm:a", "agent:zap2:local:dm:a", "agent:clank:local:dm:a"}


def test_gc_live_probe_sees_every_candidate_id_and_keeps_cross_profile_rows(store, store_b):
    """A route this store cannot resolve is alive when a SIBLING profile store holds the row: the
    probe receives the whole candidate id set once and its answer keeps those routes."""
    sessions(store_b, "in-b")
    seed(store, [("one", "agent:b:local:dm:x", entry_json("in-b"), TS_OLD),
                 ("one", "agent:b:local:dm:y", entry_json("nope"), TS_OLD)])
    seen: list[frozenset] = []

    def probe(candidate_ids):
        seen.append(candidate_ids)
        return store_b.sessions.existing_session_ids(candidate_ids)

    outcome = store.routing.gc_orphan_routing_entries(horizon_s=0, live_session_ids=probe)

    assert seen == [frozenset({"in-b", "nope"})]  # one call, every candidate id
    assert outcome.deleted == 1 and outcome.kept_live == 1
    assert [(scope, key, text) for scope, key, text, _ts in read_rows(store)] == [
        ("one", "agent:b:local:dm:x", entry_json("in-b"))]


def test_gc_scoped_to_one_routing_scope_judges_only_that_scope(store):
    """The shared index holds several routing scopes (w1-02): the same session_key routes a live
    row under 'alpha' and a dead one under 'beta'. A pass declared against 'beta' deletes only
    'beta's row — its scan never speaks for 'alpha', and the delete carries the scope it decided
    on. The unbound whole-index arm stays for callers that bind no scope."""
    seed(store, [("alpha", "k", entry_json("sid-a"), TS_OLD),
                 ("beta", "k", entry_json("sid-b"), TS_OLD)])
    probe_seen: list[frozenset] = []

    def probe(candidate_ids):
        probe_seen.append(candidate_ids)
        return {"sid-a"}  # 'alpha's id lives in a store this pass cannot see

    outcome = store.routing.gc_orphan_routing_entries(
        horizon_s=0, live_session_ids=probe, routing_scope="beta")

    assert probe_seen == [frozenset({"sid-b"})]  # the scoped scan never sends 'alpha's id
    assert (outcome.scanned, outcome.deleted, outcome.kept_live) == (1, 1, 0)
    assert outcome.deleted_routes == (("beta", "k"),)
    assert [(s, key, text) for s, key, text, _ts in read_rows(store)] == \
        [("alpha", "k", entry_json("sid-a"))]

    kept = store.routing.gc_orphan_routing_entries(
        horizon_s=0, live_session_ids=lambda _ids: {"sid-a"}, routing_scope="alpha")
    assert (kept.scanned, kept.deleted, kept.kept_live) == (1, 0, 1)  # 'alpha's own pass keeps it


def test_gc_delete_rechecks_the_scanned_identity_and_counts_what_the_cursor_deleted(store):
    """The re-route race (w1-03): a session.create lands between the scan and the chunk delete and
    repoints g1 at a fresh live session. The delete carries the scanned id, so the fresh route
    survives; ``deleted`` reports what the cursor affected, not the doomed list, and the spared
    pair never reaches ``deleted_routes`` — the caller gets no eviction signal it must undo."""
    sessions(store, "fresh")
    seed(store, [("one", "agent:one:local:dm:g1", entry_json("ghost-1"), TS_OLD),
                 ("one", "agent:one:local:dm:g2", entry_json("ghost-2"), TS_OLD)])

    def probe(_ids):
        # the mid-window re-route: the probe is the pass's own seam between scan and deletes
        store.routing.upsert_routing_entry("agent:one:local:dm:g1", entry_json("fresh"),
                                           routing_scope="one")
        return set()

    outcome = store.routing.gc_orphan_routing_entries(horizon_s=0, live_session_ids=probe)

    assert (outcome.scanned, outcome.deleted, outcome.chunks) == (2, 1, 1)
    assert outcome.deleted_routes == (("one", "agent:one:local:dm:g2"),)
    assert [(s, key, text) for s, key, text, _ts in read_rows(store)] == \
        [("one", "agent:one:local:dm:g1", entry_json("fresh"))]
    # the failed CAS's marker names the OLD id: the fresh route the row now carries is unfenced
    assert store.routing.route_retired("agent:one:local:dm:g1", entry_json("fresh")) is False


def test_gc_deletes_in_batched_transactions_and_measures_them(store):
    """Receipt for the incident: 1,200 orphan rows GC in three bounded delete transactions, the
    slowest one far below the 20s write patience that the old fallback convoy blew through."""
    seed(store, [(f"s{i % 3}", f"agent:main:local:dm:{i}", entry_json(f"ghost-{i}"), TS_OLD)
                 for i in range(1200)])

    outcome = store.routing.gc_orphan_routing_entries(horizon_s=3600, batch_rows=500)

    assert (outcome.scanned, outcome.deleted, outcome.chunks) == (1200, 1200, 3)
    assert len(outcome.deleted_routes) == 1200
    with conn(store) as db:
        assert db.execute("SELECT 1 FROM gateway_routing").fetchall() == []
    print(f"orphan-GC receipt: deleted={outcome.deleted} chunks={outcome.chunks} "
          f"slowest_chunk_s={outcome.slowest_chunk_s:.4f}")
    # 2026-11-28 measured holds of 6.5/11.7/25.3s vs _WRITE_PATIENCE_S=20.0; a batch of 500
    # PK deletes must land orders of magnitude under the patience, or the GC is the convoy.
    assert outcome.slowest_chunk_s < 2.0


def test_gc_validates_its_age_and_batch_arguments(store):
    with pytest.raises(ValueError, match="horizon_s"):
        store.routing.gc_orphan_routing_entries(horizon_s=-1)
    with pytest.raises(ValueError, match="batch_rows"):
        store.routing.gc_orphan_routing_entries(horizon_s=0, batch_rows=0)


class _ChunkTimeout(Exception):
    """The writer-mutex timeout of the convoy repro, raised at the chunk boundary."""


class _InterruptedChunks:
    """Dies inside the Nth GC chunk transaction. ``_execute_write`` owns the commit, so a chunk
    that never began leaves neither its delete nor its marker behind."""

    def __init__(self, store, fail_nth: int) -> None:
        self._holder = store.routing._store.holder()
        self._real = self._holder._execute_write
        self._fail_nth = fail_nth
        self.chunks = 0

    def __enter__(self):
        def _counting(fn, **kwargs):
            self.chunks += 1
            if self.chunks == self._fail_nth:
                raise _ChunkTimeout(f"chunk {self.chunks} died")
            return self._real(fn, **kwargs)
        self._holder._execute_write = _counting
        return self

    def __exit__(self, *_exc):
        self._holder._execute_write = self._real
        return False


def test_interrupted_gc_pass_cannot_be_re_minted_by_the_next_rewrite(store):
    """An interrupted pass whose deletes left no marker is undone by the caller's own memory: chunk
    1 commits, chunk 2 dies, and the snapshot rewrite that follows still lists both ghosts, so the
    un-marked row comes back young and the age gate protects it for a whole horizon. The expiring
    fence written in the delete's own transaction refuses it — no ordering of the pass carries the
    durability (promoted from the wave-3 probe's T1/T2)."""
    seed(store, [("one", "agent:one:local:dm:g1", entry_json("ghost-1"), TS_OLD),
                 ("one", "agent:one:local:dm:g2", entry_json("ghost-2"), TS_OLD)])

    with _InterruptedChunks(store, fail_nth=2) as interrupted:
        with pytest.raises(_ChunkTimeout):
            store.routing.gc_orphan_routing_entries(horizon_s=3600, batch_rows=1)
    assert interrupted.chunks == 2

    assert [key for _s, key, _t, _ts in read_rows(store)] == ["agent:one:local:dm:g2"]
    # the chunk that died wrote nothing at all: the marker lives inside the delete's transaction,
    # so it rolled back with the delete rather than surviving as a fence over a live row
    assert store.routing.route_retired("agent:one:local:dm:g2", entry_json("ghost-2")) is False

    retired = store.routing.replace_routing_entries(
        {"agent:one:local:dm:g1": entry_json("ghost-1"),
         "agent:one:local:dm:g2": entry_json("ghost-2")}, routing_scope="one")

    assert retired == {"agent:one:local:dm:g1"}
    assert [key for _s, key, _t, _ts in read_rows(store)] == ["agent:one:local:dm:g2"]

    out = store.routing.gc_orphan_routing_entries(horizon_s=3600, batch_rows=10)
    assert (out.deleted, out.kept_recent) == (1, 0)
    assert read_rows(store) == []
    # the marker is the sweep's expiring form: the accepted cost is one horizon of un-routable,
    # not a permanent fence over an id the store may one day hold again
    with conn(store) as db:
        db.execute(
            "UPDATE state_meta SET value = ? WHERE key = ?",
            (json.dumps({"retired_at": TS_OLD, "expires": True}),
             route_fence_key("one", "ghost-1")))
    assert not store.routing.route_retired("agent:one:local:dm:g1", entry_json("ghost-1"))


def test_existing_session_ids_chunks_past_the_parameter_limit(store):
    """The sibling-store probe answers 500+ ids in one verb (the SQLite ``IN`` parameter cap)."""
    sessions(store, *(f"s{i}" for i in range(601)))
    found = store.sessions.existing_session_ids([f"s{i}" for i in range(605)])
    assert found == {f"s{i}" for i in range(601)}
    assert store.sessions.existing_session_ids(()) == set()


def test_gc_zero_candidates_never_calls_the_probe(store):
    """The liveness probe is production's sibling-store sweep, so a scan with no candidates
    short-circuits before it: the healthy store — zero orphans, the common input — never pays for
    the walk. (The base short-circuited into a TypeError instead: it routed the callable probe into
    the iterable arm, and the production pass landed there on every run over a clean store.)"""
    sessions(store, "live")
    store.routing.upsert_routing_entry("k-live", entry_json("live"))
    store.routing.upsert_routing_entry("k-unsound", "[1,2]")  # a stored row, still no candidate
    calls: list[frozenset] = []

    def probe(candidate_ids):
        calls.append(candidate_ids)
        return {"never-asked"}

    outcome = store.routing.gc_orphan_routing_entries(horizon_s=0, live_session_ids=probe)

    assert calls == []
    assert (outcome.scanned, outcome.deleted, outcome.kept_live, outcome.kept_recent,
            outcome.kept_namespace, outcome.chunks) == (0, 0, 0, 0, 0, 0)
    assert outcome.deleted_routes == ()
    assert store.routing.load_routing_entries() == {"k-live": entry_json("live"),
                                                    "k-unsound": "[1,2]"}


def test_gc_liveness_parameter_is_callable_only(store):
    """The static id-set arm had no production caller, only tests: the parameter is the probe, and
    an iterable handed to it fails at the call site instead of silently reading as an answer."""
    store.routing.upsert_routing_entry("k-orphan", entry_json("gone"))
    with pytest.raises(TypeError):
        store.routing.gc_orphan_routing_entries(horizon_s=0, live_session_ids={"gone"})
    assert store.routing.load_routing_entries() == {"k-orphan": entry_json("gone")}


# ── gateway wrapper pass ─────────────────────────────────────────────────────
# ``SessionStore.gc_orphan_routes`` is the GC pass as the gateway runs it: the sibling sweep is
# its probe, and the fail-safe for an unreadable sibling is the pass's own durability claim —
# it rides here, the suite the pass ships with.


def _wrapper_store(tmp_path, monkeypatch):
    """A ``SessionStore`` over the test's launch root, the shape the gateway e2e uses."""
    import hermes_constants

    from gateway.config import GatewayConfig
    from gateway.session import SessionStore

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: tmp_path)
    return SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())


def test_gc_corrupt_sibling_keeps_its_namespace_via_the_pair_probe(store, tmp_path):
    """Corrupt-sibling e2e in the vocabulary the keep arm reads (w1-05 + w3-08): a sibling
    profile store whose bytes are garbage cannot answer for its routes, so the probe hands back
    that folder's NAMESPACE SLOT — translated at the add site, because a profile literally named
    ``main`` namespaces to ``main~`` while the bare folder name ``main`` is the DEFAULT profile's
    slot. Routes under the unresolved namespace survive; an id the pair resolves as live
    survives; a route neither answer covers drops. The sibling stores the probe opens are
    production sqlite stores.
    """
    from gateway.session_persistence import _profile_namespace_slot

    profiles = tmp_path / "profiles"
    for name in ("main", "work"):
        (profiles / name).mkdir(parents=True)
    (profiles / "main" / "state.db").write_bytes(
        b"SQLite format 3\x00" + bytes((i * 37 + 11) % 251 for i in range(8000)))
    with open_persistence(profile_scope(home=profiles / "work")) as work:
        work.sessions.create(NewSession(session_id=SessionId("in-work"), source="telegram"))
    store.routing.upsert_routing_entry("agent:main~:local:dm:1", entry_json("gone"))
    store.routing.upsert_routing_entry("agent:work:local:dm:1", entry_json("in-work"))
    store.routing.upsert_routing_entry("agent:main:local:dm:2", entry_json("gone-2"))

    def probe(candidate_ids):
        live: set = set()
        unresolved: set = set()
        for home in sorted(profiles.iterdir()):
            try:
                handle = open_persistence(profile_scope(home=home))
            except Exception:
                unresolved.add(_profile_namespace_slot(home.name))
                continue
            try:
                live |= handle.sessions.existing_session_ids(candidate_ids)
            except Exception:
                unresolved.add(_profile_namespace_slot(home.name))
            finally:
                handle.close()
        return live, unresolved

    outcome = store.routing.gc_orphan_routing_entries(horizon_s=0, live_session_ids=probe)

    assert outcome.kept_namespace >= 1  # the fail-safe spoke the keep arm's vocabulary
    assert outcome.kept_live == 1
    assert outcome.deleted_routes == (("", "agent:main:local:dm:2"),)
    assert store.routing.load_routing_entries() == {
        "agent:main~:local:dm:1": entry_json("gone"),
        "agent:work:local:dm:1": entry_json("in-work"),
    }


def test_wrapper_gc_keep_for_a_corrupt_sibling_speaks_the_namespace_slot(tmp_path, monkeypatch, caplog):
    """The gateway pass end to end (w1-05 + w3-08): ``profiles/main`` holds garbage bytes where
    its ``state.db`` should be, so the pass cannot ask it about liveness — and the fail-safe
    that keeps its routes must speak the routing key's vocabulary. A profile folder named
    ``main`` namespaces to the marked ``main~`` slot, while the bare name ``main`` is the
    DEFAULT profile's slot: adding the folder name keeps the wrong profile's dead route and
    GC's the unreadable sibling's own. The pass's INFO receipt counts the keep."""
    from gateway.config import Platform
    from gateway.session import SessionSource

    store = _wrapper_store(tmp_path, monkeypatch)
    source = SessionSource(platform=Platform.LOCAL, chat_id="cli", chat_name="CLI",
                           chat_type="dm", user_id="u-1")
    entry = store.get_or_create_session(source)
    proto = entry.to_dict()
    store.close_all_db_handles()
    corrupt = tmp_path / "profiles" / "main"
    corrupt.mkdir(parents=True)
    # A header-valid, body-garbage state.db: headerless bytes would be quarantined and replaced
    # by the store's self-heal, so this is the shape that stays unopenable.
    (corrupt / "state.db").write_bytes(
        b"SQLite format 3\x00" + bytes((i * 37 + 11) % 251 for i in range(8000)))

    def seed_route(key: str, session_id: str) -> None:
        db = store._routing_persistence
        db.routing.upsert_routing_entry(
            key, json.dumps({**proto, "session_key": key, "session_id": session_id,
                             "origin": None}),
            routing_scope=store._routing_scope())
        with conn(store) as raw:
            raw.execute("UPDATE gateway_routing SET updated_at = ? WHERE session_key = ?",
                        (1.0, key))

    seed_route("agent:main~:local:dm:ghost", "gone")   # the corrupt sibling's own route
    seed_route("agent:main:local:dm:ghost2", "gone2")  # the default profile's dead route: GC's to take
    restarted = _wrapper_store(tmp_path, monkeypatch)
    restarted._ensure_loaded()
    caplog.set_level(logging.INFO, logger="gateway.session")
    deleted = restarted.gc_orphan_routes(horizon_s=3600)

    assert deleted == 1
    durable = restarted._routing_persistence.routing.load_routing_entries(
        routing_scope=restarted._routing_scope())
    assert "agent:main~:local:dm:ghost" in durable  # base: GC'd — the skip carried the folder name
    assert "agent:main:local:dm:ghost2" not in durable  # base: kept on the dead 'main' entry
    assert any("1 unresolved-namespace" in record.getMessage() for record in caplog.records)
    restarted.close_all_db_handles()


# ── watcher lease ─────────────────────────────────────────────────────────────
# The 6h cadence clock is the pass's scheduler in gateway/run_watchers.py. It lives in this
# suite because the lease is a GC-pass property; the falsifier cluster folds the outcome INFO
# into one line and moves the harness to tests/helpers/durable.py.


class _RaisingStore:
    def gc_orphan_routes(self, **_kwargs):
        raise TypeError("'function' object is not iterable")


class _CountingStore:
    def __init__(self, deleted: int):
        self.deleted = deleted
        self.calls = 0

    def gc_orphan_routes(self, **_kwargs):
        self.calls += 1
        return self.deleted


def _watchdog_runner(session_store):
    """Minimal ``GatewayRunner`` for one ``_session_housekeeping`` call: the GC block's own
    attributes, with the cache sweeps the same housekeeping pass runs stubbed to no-ops and the
    prune silenced (``session_store_max_age_days`` unset reads 0)."""
    from gateway.run_watchers import GatewaySessionWatchersMixin

    class _Runner(GatewaySessionWatchersMixin):
        def __init__(self):
            self.session_store = session_store
            self.config = SimpleNamespace()

        def _sweep_idle_cached_agents(self):
            return 0

        async def _compact_idle_sessions_before_cache_expiry(self):
            return None

        def _sweep_agent_cache_under_pressure(self):
            return None

    return _Runner()


def test_gc_lease_stamps_only_on_a_returned_pass_and_failures_warn(caplog):
    """A pass that raised must not burn the 6h lease — the failure retries at the next
    housekeeping tick — and must not hide at DEBUG: the swallow once made a GC that crashed on
    every run indistinguishable from a healthy store."""
    runner = _watchdog_runner(_RaisingStore())
    caplog.set_level(logging.DEBUG, logger="gateway.run")
    asyncio.run(runner._session_housekeeping())

    assert "_last_routing_orphan_gc_ts" not in vars(runner)  # base: stamped anyway
    assert [r.levelname for r in caplog.records
            if "Routing orphan GC failed" in r.getMessage()] == ["WARNING"]  # base: DEBUG

    ok = _CountingStore(deleted=0)
    runner.session_store = ok
    asyncio.run(runner._session_housekeeping())
    assert ok.calls == 1  # the failed pass leased nothing: the next tick retried
    assert runner._last_routing_orphan_gc_ts == pytest.approx(time.time(), abs=5)
    asyncio.run(runner._session_housekeeping())
    assert ok.calls == 1  # and the returned pass did lease

