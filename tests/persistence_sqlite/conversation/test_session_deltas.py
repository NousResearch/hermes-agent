"""8915 v3: the per-profile deltas DB — writer-side contract (t_5e5c073d card).

The tombstone DB (``session_deltas.db`` beside ``state.db``) is the ONLY thing the
gateway's session-list gate watches, so its writer-side law is what makes message
traffic invisible and membership changes immediate. Pinned here, per the card:

1. property: message-only transactions write ZERO tombstones (a 500-message burst
   leaves the gate stat byte-identical);
2. table-driven: each audited mutation emits EXACTLY the expected id set — rotation
   = exactly parent+child, first message = exactly once per session, second = none;
3. the ORDERING RULE: the tombstone exists only after the state.db commit (mid-txn
   the gate has not moved; a rolled-back transaction declares nothing);
4. consume is a read+clear: the ids come out once; a locked deltas DB DEFERS
   (ids=None, file intact — never a discard of pending tombstones) so the caller
   keeps the previous gate signature and retries next poll;
5. damage self-heals to empty and reports healthy=False (cold rebuild, never a
   silently-empty delta).
"""

from __future__ import annotations

import sqlite3

import pytest

from persistence.sqlite import deltas
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import (
    create_session,
    delete_session,
    reopen_session,
    set_session_archived,
    set_session_pinned,
    update_session_cwd,
)
from persistence.sqlite.conversation._store.titles import set_session_title


@pytest.fixture
def holder(tmp_path):
    h = StoreHolder(tmp_path / "state.db")
    yield h
    h.close()
    deltas._reset_writer_connections_for_tests()


def _drain(h: StoreHolder) -> list[str]:
    """What the gateway's next poll would consume (ids the taps emitted since)."""
    ids, healthy = deltas.consume_deltas(h.db_path)
    assert healthy and ids is not None
    return sorted(ids)


# ── acceptance 1: message traffic is invisible BY CONSTRUCTION ───────────────


def test_message_burst_writes_zero_tombstones(holder):
    create_session(holder, "s1", "cli")
    assert _drain(holder) == ["s1"]  # the create itself is membership
    append_message(holder, session_id="s1", role="user", content="first")
    assert _drain(holder) == ["s1"]  # the FIRST message qualifies
    gate = deltas.gate_signature(holder.db_path)
    assert gate is not None
    for i in range(500):
        append_message(holder, session_id="s1", role="user", content=f"msg {i}")
    assert (
        deltas.gate_signature(holder.db_path) == gate
    )  # byte-identical: mtime, size, ino
    assert _drain(holder) == []  # and there is nothing to consume


def test_first_message_qualifies_exactly_once(holder):
    create_session(holder, "s1", "cli")
    _drain(holder)
    append_message(holder, session_id="s1", role="user", content="first")
    assert _drain(holder) == ["s1"]  # once
    append_message(holder, session_id="s1", role="user", content="second")
    assert _drain(holder) == []  # the second NEVER


# ── acceptance 2: each mutation emits EXACTLY its id set ─────────────────────


def _fresh(tmp_path, sid):
    # The tap arms only beside a store actually named state.db (the profile law) —
    # so each mutation gets its OWN directory holding a real state.db.
    home = tmp_path / sid
    home.mkdir()
    h = StoreHolder(home / "state.db")
    create_session(h, sid, "cli")
    return h


def test_membership_and_identity_mutations(tmp_path):
    h = _fresh(tmp_path, "m1")
    try:
        assert _drain(h) == ["m1"]  # create
        set_session_title(h, "m1", "Renamed")
        assert _drain(h) == ["m1"]  # title set
        set_session_pinned(h, "m1", True)
        assert _drain(h) == ["m1"]  # pin
        update_session_cwd(h, "m1", str(tmp_path))
        if not _drain(h):  # no-op if cwd unchanged (guard in update_session_cwd itself)
            pytest.fail("cwd identity tap missing")
        set_session_archived(h, "m1", True)
        assert _drain(h) == ["m1"]  # archive (membership)
        set_session_archived(h, "m1", False)
        assert _drain(h) == ["m1"]  # restore (membership)
        append_message(h, session_id="m1", role="user", content="hello")
        assert _drain(h) == ["m1"]  # first message
        delete_session(h, "m1", media_root=str(tmp_path / "media"))
        assert _drain(h) == ["m1"]  # delete (membership)
    finally:
        h.close()


def test_rotation_emits_exactly_parent_and_child(tmp_path):
    h = StoreHolder(tmp_path / "state.db")
    try:
        create_session(h, "parent", "cli")
        append_message(h, session_id="parent", role="user", content="hi")
        _drain(h)
        publish_compression_child(
            h,
            parent_session_id="parent",
            child_session_id="child",
            source="cli",
            messages=[{"role": "user", "content": "carried"}],
            require_compression_lease=False,
            require_lease_refresh=False,
        )
        # The compound's audit: EXACTLY the two membership ids. The cloned messages
        # add nothing (the child's clone-bump rides the child's own id; the parent's
        # count was already non-zero).
        assert _drain(h) == ["child", "parent"]
        assert _drain(h) == []
    finally:
        h.close()


def test_reopen_declares_restore(holder):
    create_session(holder, "s1", "cli")
    append_message(holder, session_id="s1", role="user", content="hi")
    _drain(holder)
    reopen_session(holder, "s1")
    assert _drain(holder) == [
        "s1"
    ]  # membership restore, even though nothing else moved


# ── the ORDERING RULE: flag AFTER the flagpole ───────────────────────────────


def test_tombstone_invisible_inside_the_transaction(holder):
    """Mid-transaction the gate must NOT have moved: a gateway that refetched on this
    stat could re-cache pre-commit rows. Only after the commit does the flag fly."""
    create_session(holder, "s1", "cli")
    _drain(holder)
    gate_before = deltas.gate_signature(holder.db_path)
    seen_mid_txn = []

    def _txn(conn):
        holder.note_list_mutation("mid")
        seen_mid_txn.append(deltas.gate_signature(holder.db_path))
        conn.execute(
            "INSERT INTO sessions (id, source, started_at, message_count) "
            "VALUES ('mid', 'cli', 1, 0)"
        )

    holder._execute_write(_txn)
    assert seen_mid_txn == [gate_before]  # not flushed pre-commit
    # gate_changed (racy-treats-as-changed) is the observable law, NOT a stat-value
    # diff: the flush commit can share its mtime tick (this fs quantizes ~4 ms) with
    # the previous write — same tick still reads as CHANGED to the gate.
    assert deltas.gate_changed(gate_before, holder.db_path)  # flushed after
    assert _drain(holder) == ["mid"]


def test_rolled_back_transaction_deletes_nothing(holder):
    create_session(holder, "s1", "cli")
    _drain(holder)
    gate_before = deltas.gate_signature(holder.db_path)

    def _txn(conn):
        holder.note_list_mutation("ghost")
        raise RuntimeError("aborted")

    with pytest.raises(RuntimeError):
        holder._execute_write(_txn)
    assert (
        deltas.gate_signature(holder.db_path) == gate_before
    )  # declaration died with the txn
    assert _drain(holder) == []


def test_declaration_outside_a_transaction_is_a_noop(holder):
    holder.note_list_mutation(
        "loose"
    )  # read paths / stray callers cannot move the gate
    assert deltas.gate_signature(holder.db_path) is None


# ── consume semantics ────────────────────────────────────────────────────────


def test_consume_is_read_and_clear_once(holder):
    deltas.tombstone_writes(holder.db_path, ["b", "a", "a"])  # dedup on write
    ids, healthy = deltas.consume_deltas(holder.db_path)
    assert healthy and sorted(ids) == ["a", "b"]
    ids2, healthy2 = deltas.consume_deltas(holder.db_path)
    assert healthy2 and ids2 == []


def test_busy_deltas_db_never_blocks_the_consumer(holder):
    """A locked deltas DB costs the poll NOTHING but a deferred retry: consume
    returns ids=None ("deferred") with the file intact — it must NEVER discard the
    DB (an earlier revision did, deleting the pending tombstone) and the caller
    must not treat the gate as observed."""
    deltas.tombstone_writes(holder.db_path, ["x"])
    blocker = sqlite3.connect(
        deltas.deltas_path_for(holder.db_path), isolation_level=None
    )
    blocker.execute("BEGIN EXCLUSIVE")
    try:
        ids, healthy = deltas.consume_deltas(holder.db_path)
        assert ids is None and healthy  # DEFERRED: nothing consumed, file intact
    finally:
        blocker.execute("COMMIT")
        blocker.close()
    ids, healthy = deltas.consume_deltas(holder.db_path)
    assert healthy and ids == ["x"]  # and the pending tombstone lands next poll


def test_damage_self_heals_and_forces_cold_rebuild(holder):
    deltas.tombstone_writes(holder.db_path, ["y"])
    path = deltas.deltas_path_for(holder.db_path)
    path.write_bytes(b"this is not a sqlite database at all")
    ids, healthy = deltas.consume_deltas(holder.db_path)
    assert ids == [] and healthy is False  # never a silent empty delta
    # Repaired and usable again:
    deltas.tombstone_writes(holder.db_path, ["z"])
    ids, healthy = deltas.consume_deltas(holder.db_path)
    assert healthy and ids == ["z"]


def test_truncate_ate_pre_startup_events(holder):
    """The gateway truncates at STARTUP before the cold scan: events committed while
    the gateway was DOWN are already in state.db — their tombstones are discarded."""
    deltas.tombstone_writes(holder.db_path, ["pre"])
    deltas.truncate_deltas(holder.db_path)
    assert deltas.consume_deltas(holder.db_path) == ([], True)
    deltas.tombstone_writes(holder.db_path, ["post"])
    assert deltas.consume_deltas(holder.db_path) == (["post"], True)


def test_profile_removal_unlinks_file_and_evicts_writer_handle(holder):
    """Profile deletion must delete the deltas file (card footnote) AND evict this
    process's cached writer connection: without the eviction a later write lands on
    the deleted inode (invisible ghost) instead of the profile's next file."""
    create_session(holder, "s1", "cli")
    _drain(holder)
    set_session_pinned(holder, "s1", True)  # pending tombstone when the profile dies
    path = deltas.deltas_path_for(holder.db_path)
    assert path.exists()
    deltas.remove_deltas(holder.db_path)
    assert not path.exists() and not path.with_name(path.name + "-journal").exists()
    set_session_pinned(holder, "s1", False)  # same process writes after the delete
    assert path.exists()  # evicted handle -> fresh connection recreated the path
    assert _drain(holder) == ["s1"]  # and the tombstone is REAL, not ghost-written
