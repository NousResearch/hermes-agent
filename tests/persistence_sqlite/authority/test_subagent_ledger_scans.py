"""Finished subagent records stay for days, so the ledger writes that run around every subagent (its finish, the prune
after a dispatch, the cancel when its chat ends) must not do work that grows with them while they hold the writer."""

import json
import sqlite3
import time
from contextlib import closing

import pytest

from hermes_constants import get_hermes_home
from persistence.authority.subagents import SubagentLimits, SubagentState, SubagentWrite
from persistence_assembly import open_persistence, profile_scope

LIMITS = SubagentLimits(ttl_hours=48, max_resumable=32)


def _finish(ledger):
    assert ledger.put_subagent(subagent_id="new", expected=None, limits=LIMITS, write=SubagentWrite(
        state=SubagentState.COMPLETED, pinned=False, stop_cause=None, owner_pid=1, owner_started_at=1,
        document={"unit_id": "u-new"}, expires_at=time.time() + 3600))


def _prune(ledger):
    ledger.prune_delegation_ledger()


def _chat_ends(ledger):
    ledger.supersede_subagents_for_session(note="closed", session_key="chat")


def _steps(records, verb):
    """SQLite virtual-machine steps (in hundreds) *verb* runs on the writer of a store holding *records* finished ones."""
    now = time.time()
    with open_persistence(profile_scope(), eager=True) as store:
        store.coordination.note_subagent(subagent_id="none", note="x")  # the once-per-connection table step
        with closing(sqlite3.connect(get_hermes_home() / "state.db")) as raw:
            raw.execute("DELETE FROM resumable_subagents")
            raw.executemany(
                "INSERT INTO resumable_subagents VALUES(?, ?, 0, NULL, 1, 1, ?, ?, ?, ?)",
                [(f"sa{n}", ("completed", "expired")[n % 2], json.dumps({"unit_id": f"u{n}", "context": "x" * 6000}),
                  now, now, now + (3600 if n % 2 == 0 else -3600)) for n in range(records)])
            raw.execute("INSERT OR IGNORE INTO async_delegations(delegation_id, origin_session, state, dispatched_at,"
                        " updated_at, delivery_state) VALUES('old', 'chat', 'completed', 1.0, 1.0, 'delivered')")
            raw.commit()
        steps = []
        conn = store._store.holder()._conn
        conn.set_progress_handler(lambda: steps.append(1), 100)
        try:
            verb(store.coordination)
        finally:
            conn.set_progress_handler(None, 0)
    return len(steps)


@pytest.mark.parametrize("verb", (_finish, _prune, _chat_ends))
def test_ledger_writes_do_not_scan_finished_subagents(verb):
    few, many = _steps(4, verb), _steps(1200, verb)
    assert many <= few + 5, f"{verb.__name__}: {few} -> {many} hundred steps with 1200 finished records"


def test_a_store_with_no_room_for_the_indexes_still_saves_a_finish():
    with open_persistence(profile_scope(), eager=True) as store:
        conn = store._store.holder()._conn
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        pages = conn.execute("PRAGMA page_count").fetchone()[0]
        conn.execute(f"PRAGMA max_page_count={pages}")
        conn.execute("DROP INDEX IF EXISTS idx_resumable_subagents_unit")
        while conn.execute("PRAGMA freelist_count").fetchone()[0]:  # leave no spare page for an index to take
            conn.execute("CREATE TABLE IF NOT EXISTS filler(x)")
            conn.execute("INSERT INTO filler VALUES(zeroblob(3000))")
        _finish(store.coordination)
        assert store.coordination.get_subagent(subagent_id="new").state == SubagentState.COMPLETED
