"""OPS-615 S2.1/C1: the compression-chain CTE in ``list_sessions_rich`` seeds its walk from the parent index.

Only rows that HAVE a child can start a chain, and ``parent_session_id`` is indexed, so the seed must be an index
probe, not a scan of every session row (a full ``sessions`` scan is ~17 MB per statement on an 8k-session profile,
twice per sidebar build). Guards:

* equivalence on a store that really contains a compression chain (a store with no compression parent cannot tell
  a correct seed from a seed that admits nothing, so the fixture orders [A2, ..., Z] only if parents seed the walk), and
* an EXPLAIN QUERY PLAN guard that fails if the chain seed scans ``sessions`` or does not read the parent index.
"""

import re
import time

import pytest

from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session, list_sessions_rich


@pytest.fixture
def store(backend, scope_a):
    return backend.open(scope_a)


@pytest.fixture
def db(store):
    return store.holder()


def _seed_chain_store(db):
    """A (compression-ended root) -> A2 (continuation, newest activity); B, Z childless;
    P has a plain (non-compression) child C; R compression-ended with a reset fork F."""
    t = time.time() - 10_000
    spec = [
        ("A", None, t, t + 10), ("A2", "A", t + 20, t + 1000),
        ("B", None, t + 5, t + 500),
        ("P", None, t + 6, t + 600), ("C", "P", t + 7, t + 650),
        ("R", None, t + 8, t + 300), ("F", "R", t + 9, t + 900),
        ("Z", None, t + 1, t + 100),
    ]
    for sid, parent, started, last in spec:
        kw: dict = {"parent_session_id": parent} if parent else {}
        if sid == "F":
            kw["model_config"] = {"_reset_from": "R"}
        create_session(db, sid, "cli", **kw)
        db._conn.execute("UPDATE sessions SET started_at=?, last_activity_at=? WHERE id=?", (started, last, sid))
        append_message(db, sid, "user", f"msg {sid}")
        # last_active reads MAX(messages.timestamp) too: pin it to the intended recency.
        db._conn.execute("UPDATE messages SET timestamp=? WHERE session_id=?", (last, sid))
    for sid in ("A", "R"):
        db._conn.execute("UPDATE sessions SET ended_at=started_at+5, end_reason='compression' WHERE id=?", (sid,))
    db._conn.commit()


def _chain_statements(db, monkeypatch, **kw):
    """Run the listing, recording every (sql, params) the holder reads; return rows + the chain statements."""
    seen, real = [], db._read_all

    def spy(sql, params=()):
        seen.append((sql, list(params)))
        return real(sql, params)

    with monkeypatch.context() as m:
        m.setattr(db, "_read_all", spy)
        rows = list_sessions_rich(db, order_by_last_active=True, **kw)
    return rows, [(q, p) for q, p in seen if q.lstrip().startswith("WITH RECURSIVE chain")]


def test_chain_fixture_ranks_the_compressed_lineage_by_its_tip(db, monkeypatch):
    _seed_chain_store(db)
    rows, stmts = _chain_statements(db, monkeypatch, limit=20)
    assert len(stmts) == 1
    ids = [r["id"] for r in rows]
    # A's lineage (tip A2, last 1000) outranks everything; a seed that admits no parent ranks A by its own
    # activity (10) and so puts the lineage after B and Z.
    assert ids[0] == "A2" and ids[-1] == "Z", ids
    assert ids.index("A2") < ids.index("B") < ids.index("Z")
    assert "A" not in ids


def test_seed_still_covers_every_parent_shape(db, monkeypatch):
    """Spot-check the seed: A2, B and Z are still listed, R keeps its own row below B, and F is listed once.

    It does not prove every parent shape still seeds; it only checks the fixture's shapes.
    """
    _seed_chain_store(db)
    rows, _ = _chain_statements(db, monkeypatch, limit=20)
    ids = [r["id"] for r in rows]
    assert {"A2", "B", "Z"} <= set(ids)
    # R (compression-ended, but its only child is a reset fork) stays its own row at its own recency, below B.
    assert ids.index("B") < ids.index("R")
    assert ids.count("F") == 1


def _plan(db, sql, params):
    return [tuple(r) for r in db._read_all("EXPLAIN QUERY PLAN " + sql, params)]


def _chain_seed_details(plan):
    """Plan detail strings under the chain CTE's seed (the ``SETUP`` node of ``CO-ROUTINE chain``); the recursive
    step and the page query's own ``SCAN s`` are outside it."""
    by_id = {r[0]: r for r in plan}

    def under_seed(row):
        node = by_id.get(row[1])
        while node is not None:
            if node[3] == "SETUP" and (by_id.get(node[1]) or (0, 0, 0, ""))[3] == "CO-ROUTINE chain":
                return True
            node = by_id.get(node[1])
        return False

    return [r[3] for r in plan if under_seed(r)]


def test_chain_seed_does_not_scan_sessions(db, monkeypatch):
    """Base seeds with ``SCAN s`` + a per-row EXISTS probe: every session row is read. The seed must read the
    parent index instead; seeding by primary key over every id (full row fetches) is caught by the second check."""
    _seed_chain_store(db)
    _, stmts = _chain_statements(db, monkeypatch, limit=20)
    seed = _chain_seed_details(_plan(db, *stmts[0]))
    assert seed, "chain seed not found in the plan"
    assert not [d for d in seed if re.match(r"SCAN (s|sessions)(\s|$)", d)], seed
    assert any("idx_sessions_parent" in d for d in seed), seed
