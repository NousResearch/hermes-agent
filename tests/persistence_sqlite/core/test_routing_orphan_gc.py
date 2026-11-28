"""Orphan GC of ``gateway_routing`` (``gc_orphan_routing_entries``).

Rows whose entry names a session id no store on the volume holds a row for persist forever
otherwise: prune paths only sweep routes of rows they themselves delete, and the snapshot
rewrite re-persists every in-memory entry — measured 20,302 of 26,939 rows orphaned on a
production store on 2026-11-28. These cases pin the GC's keeps (live rows, caller-declared
cross-profile liveness, young rows without a fence, skipped namespaces) and its drops
(provable orphans at any age under a route fence; unmarked ones only past the horizon), and
the batching that keeps every delete transaction far below the writer-mutex patience.
"""

from __future__ import annotations

import json
import sqlite3
import time

import pytest

from persistence import SessionId
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope, store_location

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


def _conn(store) -> sqlite3.Connection:
    location = store_location(store.scope)
    assert location is not None  # the fixture's eager open created the file
    conn = sqlite3.connect(location)
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def _entry(session_id: str) -> str:
    return json.dumps({"session_id": session_id})


def _seed(store, rows) -> None:
    """Direct ``INSERT`` seed (the ``test_routing_delete.py`` neighborhood pattern): the only way
    to place a row with a chosen ``updated_at``, or one the save-time fence would refuse."""
    with _conn(store) as conn:
        conn.executemany("INSERT INTO gateway_routing VALUES (?, ?, ?, ?)", rows)


def _rows(store) -> list[tuple]:
    with _conn(store) as conn:
        return [tuple(row) for row in conn.execute(
            "SELECT scope, session_key, entry_json FROM gateway_routing ORDER BY scope, session_key")]


def _sessions(store, *ids: str) -> None:
    for sid in ids:
        store.sessions.create(NewSession(session_id=SessionId(sid), source="local"))


def test_gc_drops_orphans_and_keeps_live_and_unnameable(store):
    """The core fixture: session rows + routing entries incl. orphans via the store API, run GC,
    orphans gone, live kept. Entries naming no session id are not the GC's to take."""
    _sessions(store, "live")
    store.routing.upsert_routing_entry("k-live", _entry("live"))
    store.routing.upsert_routing_entry("k-orphan", _entry("ghost"))
    store.routing.upsert_routing_entry("k-array", "[1,2]")
    store.routing.upsert_routing_entry("k-null", '{"session_id": null}')
    store.routing.upsert_routing_entry("k-number", '{"session_id": 7}')

    outcome = store.routing.gc_orphan_routing_entries(horizon_s=0)

    assert outcome.deleted == 1
    assert outcome.deleted_routes == (("", "k-orphan"),)
    left = store.routing.load_routing_entries()
    assert set(left) == {"k-live", "k-array", "k-null", "k-number"}


def test_gc_age_gates_unmarked_candidates_and_deletes_a_fenced_row_at_any_age(store):
    _seed(store, [("one", "agent:one:a:old", _entry("gone-old"), TS_OLD),
                  ("one", "agent:one:a:young", _entry("gone-young"), time.time())])
    # A live fence over a freshly (directly) seeded row: the fence proves the retirement, so the
    # age gate must not protect it. (``fence_retired_routes`` also drops existing matches, hence
    # fencing first and seeding the row after.)
    store.routing.fence_retired_routes(["drop"], namespace="one")
    _seed(store, [("one", "agent:one:a:drop", _entry("drop"), time.time())])

    outcome = store.routing.gc_orphan_routing_entries(horizon_s=3600)

    assert outcome.deleted == 2 and outcome.kept_recent == 1
    assert _rows(store) == [("one", "agent:one:a:young", _entry("gone-young"))]


def test_gc_respects_caller_live_set_and_skip_namespaces(store):
    store.routing.upsert_routing_entry("agent:zap:local:dm:a", _entry("zap-session"))
    store.routing.upsert_routing_entry("agent:clankville:local:dm:a", _entry("cville-session"))
    store.routing.upsert_routing_entry("agent:main:local:dm:a", _entry("dead-session"))

    outcome = store.routing.gc_orphan_routing_entries(
        horizon_s=0, live_session_ids={"cville-session"}, skip_namespaces={"zap"})

    assert outcome.deleted == 1 and outcome.deleted_routes == (("", "agent:main:local:dm:a"),)
    assert outcome.kept_live == 1 and outcome.kept_namespace == 1
    assert set(store.routing.load_routing_entries()) == {
        "agent:zap:local:dm:a", "agent:clankville:local:dm:a"}


def test_gc_live_probe_sees_every_candidate_id_and_keeps_cross_profile_rows(store, store_b):
    """A route this store cannot resolve is alive when a SIBLING profile store holds the row: the
    probe receives the whole candidate id set once and its answer keeps those routes."""
    _sessions(store_b, "in-b")
    _seed(store, [("one", "agent:b:local:dm:x", _entry("in-b"), TS_OLD),
                  ("one", "agent:b:local:dm:y", _entry("nope"), TS_OLD)])
    seen: list[frozenset] = []

    def probe(candidate_ids):
        seen.append(candidate_ids)
        return store_b.sessions.existing_session_ids(candidate_ids)

    outcome = store.routing.gc_orphan_routing_entries(horizon_s=0, live_session_ids=probe)

    assert seen == [frozenset({"in-b", "nope"})]  # one call, every candidate id
    assert outcome.deleted == 1 and outcome.kept_live == 1
    assert _rows(store) == [("one", "agent:b:local:dm:x", _entry("in-b"))]


def test_gc_deletes_in_batched_transactions_and_measures_them(store):
    """Receipt for the incident: 1,200 orphan rows GC in three bounded delete transactions, the
    slowest one far below the 20s write patience that the old fallback convoy blew through."""
    _seed(store, [(f"s{i % 3}", f"agent:main:local:dm:{i}", _entry(f"ghost-{i}"), TS_OLD)
                  for i in range(1200)])

    outcome = store.routing.gc_orphan_routing_entries(horizon_s=3600, batch_rows=500)

    assert (outcome.scanned, outcome.deleted, outcome.chunks) == (1200, 1200, 3)
    assert len(outcome.deleted_routes) == 1200
    with _conn(store) as conn:
        assert conn.execute("SELECT 1 FROM gateway_routing").fetchall() == []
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


def test_existing_session_ids_chunks_past_the_parameter_limit(store):
    """The sibling-store probe answers 500+ ids in one verb (the SQLite ``IN`` parameter cap)."""
    _sessions(store, *(f"s{i}" for i in range(601)))
    found = store.sessions.existing_session_ids([f"s{i}" for i in range(605)])
    assert found == {f"s{i}" for i in range(601)}
    assert store.sessions.existing_session_ids(()) == set()
