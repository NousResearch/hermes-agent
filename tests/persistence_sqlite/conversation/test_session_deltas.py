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

import os
import sqlite3
import threading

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
from tui_gateway import session_list_cache as slc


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


# ── churn law (t_f527aee3, 2026-12-13): contention never unlinks the gate ────
#
# Measured live: a busy profile's gate file went through 22 inode transitions in
# 900 s with zero observable absence while committed tombstones vanished silently.
# Two unlinkers, both pinned below: truncate discarded on "database is locked"
# (race_repro3 on the parent card), and an alternating-thread tap treated the
# cached connection's cross-thread ProgrammingError as file DAMAGE — an unlink
# needing NO lock and NO other process (the dominant churn engine).

def test_truncate_defers_on_lock_and_keeps_pending_tombstone(holder):
    """A truncate racing a writer's EXCLUSIVE lock DEFERS: the healthy file
    survives untouched (same mtime, size, inode) and the committed tombstone
    lands next poll. The earlier revision discarded on ANY open error and
    unlinked the DB with the pending tombstone inside it."""
    deltas.tombstone_writes(holder.db_path, ["held"])
    gate = deltas.gate_signature(holder.db_path)
    assert gate is not None
    blocker = sqlite3.connect(
        deltas.deltas_path_for(holder.db_path), isolation_level=None
    )
    blocker.execute("BEGIN EXCLUSIVE")
    try:
        deltas.truncate_deltas(holder.db_path)  # open blocks, busy timeout, DEFER
    finally:
        blocker.execute("COMMIT")
        blocker.close()
    assert deltas.gate_signature(holder.db_path) == gate  # file intact: same inode
    assert deltas.consume_deltas(holder.db_path) == (["held"], True)  # not lost


def test_truncate_damage_still_self_heals(holder):
    """The flip side of the defer fix: REAL damage must still be repaired —
    discard, recreate, healthy empty gate. Only lock/busy defers."""
    deltas.tombstone_writes(holder.db_path, ["junked"])
    deltas.deltas_path_for(holder.db_path).write_bytes(
        b"this is not a sqlite database at all"
    )
    deltas.truncate_deltas(holder.db_path)
    assert deltas.consume_deltas(holder.db_path) == ([], True)  # repaired, empty
    deltas.tombstone_writes(holder.db_path, ["post-heal"])
    assert deltas.consume_deltas(holder.db_path) == (["post-heal"], True)


def test_alternating_thread_tap_never_discards(holder):
    """A tap from a different thread must SHARE the cached handle (the connection
    is opened threadsafe and serialised per handle). The earlier revision shared a
    same-thread connection, so the second thread's tap raised ProgrammingError,
    that was classified as DAMAGE, and the discard+recreate UNLINKED a healthy
    file — losing the first thread's committed tombstone. The live box measured
    this per thread-alternation on busy profiles."""
    deltas.tombstone_writes(holder.db_path, ["A1"])
    gate_a = deltas.gate_signature(holder.db_path)
    assert gate_a is not None
    errors: list[BaseException] = []

    def _tap_b():
        try:
            deltas.tombstone_writes(holder.db_path, ["B1"])
        except BaseException as exc:  # surfaced via the list, never silenced
            errors.append(exc)

    t = threading.Thread(target=_tap_b)
    t.start()
    t.join()
    assert not errors
    gate_b = deltas.gate_signature(holder.db_path)
    assert gate_b is not None and gate_b[2] == gate_a[2]  # same inode: no unlink
    assert deltas.consume_deltas(holder.db_path) == (["A1", "B1"], True)  # both live


def test_ghost_writer_handle_reopens_and_retaps(holder):
    """Another process replacing the deltas file under the cached writer handle
    (a damage repair elsewhere, a pre-fix truncate, a profile delete+recreate)
    must NOT leave this process ghost-writing into the handle's dead inode: the
    inode ghost guard reopens ON TOP of the current file and the tombstone lands
    beside whatever the other process already committed there. The earlier
    revision did survive (SQLite flags writes to a deleted file) but survived by
    DISCARDING the new file — deleting the other process's pending tombstones."""
    deltas.tombstone_writes(holder.db_path, ["cached"])
    assert deltas.consume_deltas(holder.db_path) == (["cached"], True)
    path = deltas.deltas_path_for(holder.db_path)
    before = deltas.gate_signature(holder.db_path)
    assert before is not None
    old_ino = before[2]
    # A second process replaces the file under us: unlink + fresh create, and
    # commits a tombstone of its own into the fresh file.
    os.unlink(path)
    interloper = deltas._connect(path, write=True)
    interloper.execute("INSERT OR IGNORE INTO deltas(session_id) VALUES ('keeper')")
    interloper.commit()
    interloper.close()
    replaced = deltas.gate_signature(holder.db_path)
    assert replaced is not None and replaced[2] != old_ino
    deltas.tombstone_writes(holder.db_path, ["ghosted"])
    ids, healthy = deltas.consume_deltas(holder.db_path)
    assert healthy and ids is not None  # not None: consumed cleanly
    assert sorted(ids) == ["ghosted", "keeper"]  # (consume scans rowid order)


def test_gate_less_profile_still_caches_via_fallback_store(holder):
    """Card t_f527aee3 do-3: a profile whose gate file is ABSENT and cannot be
    recreated (read-only profile dir) must NOT lose caching — observe_gate
    degrades that profile to the bounded state.db-signature fallback. The only
    None a surface may see is 'no state.db at all'."""
    slc.reset()
    create_session(holder, "s1", "cli")  # settle a first-sight observation
    first = slc.observe_gate(holder.db_path)
    assert first is not None and first[0] != "fallback-store"
    path = deltas.deltas_path_for(holder.db_path)
    try:
        deltas._reset_writer_connections_for_tests()  # this process: no cached handle
        os.unlink(path)  # the gate is gone
        holder.db_path.parent.chmod(0o500)  # and cannot be re-created
        assert deltas.gate_signature(holder.db_path) is None
        sig = slc.observe_gate(holder.db_path)
        assert sig is not None  # NOT None: the profile stays cacheable
        assert sig[0] == "fallback-store"  # bounded state.db signature
    finally:
        holder.db_path.parent.chmod(0o700)
        slc.reset()
        deltas._reset_writer_connections_for_tests()


def test_first_sight_under_lock_never_unlinks_and_self_heals(holder):
    """Card t_f527aee3 do-1/3 on the exact lock shape the RCA measured: a
    first-sight observation racing a foreign EXCLUSIVE lock must DEFER — the
    deltas file (here: the zero-byte file the lock-holder itself created) is
    left PRESENT and untouched. The deployed pre-fix revision unlinked it
    ("damage or lock-during-create: the file is disposable"), which is the
    unlink half of the live churn. The locked poll may transiently return None
    (consume-defer with no previous signature — retry-next-poll law), and the
    very next poll rides the real gate: a profile is never permanently
    gate-less while its profile dir is writable."""
    slc.reset()
    path = deltas.deltas_path_for(holder.db_path)
    assert not path.exists()  # fresh profile: no gate yet
    blocker = sqlite3.connect(str(path), isolation_level=None)
    blocker.execute("BEGIN EXCLUSIVE")  # holder CREATES the file and locks it
    try:
        assert path.exists()
        sig = slc.observe_gate(holder.db_path)  # truncate + consume DEFER
        assert path.exists()  # the fix's tell: pre-fix this unlink-left-absent
        assert sig is None or sig[0] != "fallback-store"  # transient, per law
    finally:
        try:
            blocker.execute("COMMIT")  # may fail: holder created the file it locks
        except Exception:  # health: allow BLE001 -- the lock drops at close regardless
            pass
        blocker.close()
    sig2 = slc.observe_gate(holder.db_path)  # next poll rides the real gate
    assert sig2 is not None and sig2[0] != "fallback-store"
    assert path.exists()  # and the gate is still there, healthy
    slc.reset()
    deltas._reset_writer_connections_for_tests()
