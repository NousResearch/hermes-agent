"""8915 v3 round 2 (review finding audit): the mutations the tap audit first MISSED,
now pinned table-driven at their real entry points. Each test drives the production
verb (mutation-API delete, the canonical branch/reset verbs, local /new's
reset_target, the handoff heal, the hosted-room label) and asserts the deltas DB
emits EXACTLY the ids that verb moves on the list — nothing more, nothing less.

- authority delete verb -> exactly the deleted ids (membership);
- reset verb / local /new -> exactly parent + child (rotation compound; the child
  leg is declared by _publish_child_session_row, the parent leg by the verb);
- branch verb -> exactly the child (the parent row stays open);
- handoff heal -> every moved segment plus the title head (identity + membership);
- the ancestors=True lane repoint -> every compression-ancestry row the UPDATE
  rewrote, whether or not a handed-off receipt names it (deduped with the handoff);
- room label -> the labeled id on success; a TitleConflict abort declares NOTHING.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from persistence.authority import runtime as rt
from persistence.conversation.sessions import TitleConflict
from persistence.sqlite import deltas
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from tests.persistence_sqlite.authority._admission_support import EPOCH
from tests.persistence_sqlite.authority.test_binding_local import make_binding, reserved
from tests.persistence_sqlite.authority.test_binding_local import seed as seed_store
from tests.persistence_sqlite.authority.test_mutate import LOCAL, PRINCIPAL, lineage, plain, transcript


@pytest.fixture(autouse=True)
def _no_leaked_writer_handles():
    yield
    deltas._reset_writer_connections_for_tests()


def _drain(store: Any) -> list[str]:
    ids, healthy = deltas.consume_deltas(store.store_path)
    assert healthy and ids is not None
    return sorted(ids)


def _all_ids(store: Any) -> set[str]:
    return {row[0] for row in store.holder()._read_all("SELECT id FROM sessions")}


def _mutate(store: Any, command: Any, session_id: str, **kwargs: Any) -> Any:
    return store.runtime.mutate(1, principal_id=PRINCIPAL, session_id=session_id, request_id="req-tap",
                                expected_revision=kwargs.pop("expected_revision", 0),
                                command=command, owner=None, **kwargs)


def _raw(store: Any, *statements: tuple[str, tuple]) -> None:
    def write(conn):
        for sql, params in statements:
            conn.execute(sql, params)
    store.holder()._execute_write(write)


# ── finding 1: the mutation-API delete chain declares its ids ────────────────


def test_authority_delete_verb_emits_exactly_the_deleted_ids(store):
    seed_store(store, plain("s-del"))
    assert _drain(store) == ["s-del"]  # the seeded birth (a raw seed write taps nothing: this is the seed path's own audit)
    _mutate(store, rt.Delete(), "s-del", expected_generation=0)
    assert _drain(store) == ["s-del"]  # delete = membership, exactly the walked ids
    assert _drain(store) == []


def test_authority_delete_refusal_declares_nothing(store):
    seed_store(store, plain("s-del"))
    _drain(store)
    with pytest.raises(Exception, match="revision_conflict"):
        _mutate(store, rt.Delete(), "s-del", expected_revision=99, expected_generation=0)
    assert _drain(store) == []  # the refused write's declaration died with the transaction


# ── findings 2+3: the rotation compounds of the canonical verbs and local /new ─


def test_mutation_reset_verb_emits_parent_and_child(store, frozen):
    seed_store(store, lineage, transcript(), reserved(make_binding()))
    _drain(store)
    before = _all_ids(store)
    _mutate(store, rt.Reset(), LOCAL, expected_generation=0)
    born = _all_ids(store) - before
    assert len(born) == 1  # the child row _publish_child_session_row inserted
    assert _drain(store) == sorted({LOCAL} | born)  # exactly the compound: regrouped parent + born child
    assert _drain(store) == []


def test_mutation_branch_verb_emits_only_the_child(store, frozen):
    seed_store(store, lineage, transcript(), reserved(make_binding()))
    _drain(store)
    before = _all_ids(store)
    _mutate(store, rt.Branch(), LOCAL, expected_generation=0)
    born = _all_ids(store) - before
    assert len(born) == 1
    # The branch keeps the parent open (no closure leg) — so the child alone is the
    # EXACT set; its title (set inside the same txn, same id) must not double-count.
    assert _drain(store) == sorted(born)


def test_local_new_reset_target_emits_parent_and_child(store, frozen):
    seed_store(store, reserved(make_binding()))
    _drain(store)
    entry = {"session_key": f"agent:main:local:dm:new-{LOCAL}", "session_id": "child-nl",
             "created_at": time.time(), "updated_at": time.time(),
             "origin": {"chat_id": LOCAL, "chat_type": "dm", "user_id": PRINCIPAL, "platform": "local"},
             "platform": "local", "chat_type": "dm", "display_name": None, "is_fresh_reset": True}
    store.bindings.reset_target(epoch=EPOCH, parent_session_id=LOCAL, entry=entry)
    assert _drain(store) == sorted({LOCAL, "child-nl"})  # parent regroup leg + child birth, nothing else
    assert _drain(store) == []


# ── finding 4: the handoff declares every segment whose identity/title moved ──


def test_handoff_heal_declares_every_moved_segment(store):
    seed_store(store)
    now = time.time()
    _raw(
        store,
        ("INSERT INTO sessions(id, source, started_at, title, title_source) VALUES(?,?,?,?,?)",
         ("own-1", "local", now, "My Chat", "user")),
        ("INSERT INTO sessions(id, source, started_at) VALUES(?,?,?)", ("seg-1", "local", now)),
        ("INSERT INTO sessions(id, source, started_at, session_key) VALUES(?,?,?,?)",
         ("lane-t", "matrix", now, "matrix:room-1")),
        ("INSERT INTO state_meta(key, value) VALUES(?,?)", (POLICY_PREFIX + "own-1",
         '{"profile_id":"default","principal_id":"u1","session_id":"own-1",'
         '"route":"agent:main:local:dm:own-1","entry":{"session_id":"lane-t"},'
         '"lineage":["own-1","seg-1","lane-t"],'
         '"policy":{"source":"local","model":"m","cwd":"/w","request_json":"{}"}}')),
    )
    assert _drain(store) == []  # the seed writes are not audited list mutations
    handed = store.bindings.release_handed_off_receipts(epoch=EPOCH, lanes=frozenset({"matrix"}))
    assert "own-1" in handed  # the verb really ran
    # Every segment took the lane's identity and the name moved owner<->head: the
    # full lineage is the change set (segments ∪ {target}, deduped).
    assert _drain(store) == ["lane-t", "own-1", "seg-1"]


def test_handoff_of_a_malformed_receipt_declares_nothing(store):
    seed_store(store)
    now = time.time()
    _raw(
        store,
        ("INSERT INTO sessions(id, source, started_at, session_key) VALUES(?,?,?,?)",
         ("lane-t", "matrix", now, "matrix:room-1")),
        ("INSERT INTO state_meta(key, value) VALUES(?,?)", (POLICY_PREFIX + "own-1",
         '{"entry":{"session_id":"lane-t"},"route":"agent:main:local:dm:own-1","lineage":[3]}')),
    )
    handed = store.bindings.release_handed_off_receipts(epoch=EPOCH, lanes=frozenset({"matrix"}))
    assert handed == {}
    assert _drain(store) == []  # a skipped receipt moves no rows and declares no ids


# ── finding 5 (round-2 ruling): the ancestors=True lane repoint declares its walk ─


def test_lane_repoint_declares_every_compression_ancestor(store):
    """``record_session_peer(include_compression_ancestors=True, messaging_lane=True)``
    rewrites the lane-identity group on EVERY row the compression-lineage walk
    returns, so the walk's id set is the change set — the handoff's own tap covers
    only ``segments ∪ {target}`` per handed-off receipt, and an ancestor no receipt
    names would otherwise never reach the list (t_e488f274). Exact id sets, both
    shapes: no receipt guards the chain, and a receipt whose target the repoint
    moved (its ``lineage`` is the ``/new`` segment chain, so the intermediate
    compression row is not in it — the window ``_untracked_steps`` exists to heal).
    """
    seed_store(store)
    now = time.time()
    _raw(
        store,
        # a-1 <- a-2 <- a-3: a compression chain no local receipt guards at all.
        ("INSERT INTO sessions(id, source, started_at, end_reason) VALUES(?,?,?,?)",
         ("a-1", "local", now, "compression")),
        ("INSERT INTO sessions(id, source, started_at, parent_session_id, end_reason) VALUES(?,?,?,?,?)",
         ("a-2", "local", now, "a-1", "compression")),
        ("INSERT INTO sessions(id, source, started_at, parent_session_id) VALUES(?,?,?,?)",
         ("a-3", "local", now, "a-2")),
        # own-9 <- b-2 <- b-3: the same chain, guarded by a receipt whose current
        # physical target is b-3 and whose lineage names only its endpoints.
        ("INSERT INTO sessions(id, source, started_at, end_reason) VALUES(?,?,?,?)",
         ("own-9", "local", now, "compression")),
        ("INSERT INTO sessions(id, source, started_at, parent_session_id, end_reason) VALUES(?,?,?,?,?)",
         ("b-2", "local", now, "own-9", "compression")),
        ("INSERT INTO sessions(id, source, started_at, parent_session_id) VALUES(?,?,?,?)",
         ("b-3", "local", now, "b-2")),
        ("INSERT INTO state_meta(key, value) VALUES(?,?)", (POLICY_PREFIX + "own-9",
         '{"profile_id":"default","principal_id":"u1","session_id":"own-9",'
         '"route":"agent:main:local:dm:own-9","entry":{"session_id":"b-3"},'
         '"lineage":["own-9","b-3"],'
         '"policy":{"source":"local","model":"m","cwd":"/w","request_json":"{}"}}')),
    )
    assert _drain(store) == []  # the seed writes are not audited list mutations
    peer = dict(source="matrix", user_id=PRINCIPAL, session_key="***",
                chat_id="room-1", chat_type="group")

    store.routing.record_session_peer("a-3", messaging_lane=True, include_compression_ancestors=True, **peer)
    unguarded = _drain(store)

    store.routing.record_session_peer("b-3", messaging_lane=True, include_compression_ancestors=True, **peer)
    assert store.holder()._read_one("SELECT 1 FROM state_meta WHERE key = ?",
                                    (POLICY_PREFIX + "own-9",)) is None  # the handoff really ran
    handed_off = _drain(store)
    # Both halves read at once, so a reverting change shows its whole damage: the walk of a
    # chain no receipt guards, and for the guarded one the handoff's segments ∪ {target} PLUS
    # b-2, the intermediate compression row the receipt's lineage never names (own-9/b-3 are
    # declared by both taps and dedup to one row each).
    assert (unguarded, handed_off) == (["a-1", "a-2", "a-3"], ["b-2", "b-3", "own-9"])
    assert _drain(store) == []


# ── recommended (same verb class): the hosted-room label ─────────────────────


def test_room_label_taps_the_labeled_row_and_conflict_declares_nothing(store):
    seed_store(store)
    now = time.time()
    _raw(
        store,
        ("INSERT INTO sessions(id, source, started_at) VALUES(?,?,?)", ("s-a", "api_server", now)),
        ("INSERT INTO sessions(id, source, started_at) VALUES(?,?,?)", ("s-b", "api_server", now)),
    )
    _drain(store)
    store.hosted_rooms.label_room_session(epoch=EPOCH, session_id="s-a", title="Group: r7")
    assert _drain(store) == ["s-a"]  # title + hidden=1 are list-visible
    with pytest.raises(TitleConflict):
        store.hosted_rooms.label_room_session(epoch=EPOCH, session_id="s-b", title="Group: r7")
    assert _drain(store) == []  # the refused label aborted its transaction: nothing declared
