"""``local_receipt`` answers a missing receipt row from what the WHOLE store proves, not from that
one row (t_6fd3748f). Incident: ``local-5b43e18a…`` — dead since 2026-11-29 with zero durable trace —
was asked for 2,897 times in one day because ``storage_unavailable`` reads as "maybe later" to every
wake producer, forever, across restarts.

The refusal is final (``not_found``) exactly when receipt, retired fence and sessions row are ALL
absent: ``commit_local_session`` inserts the row, the route and the receipt in ONE ``_execute_write``,
and retirement writes the fence in the same transaction as the deletes, so a committed reader can
never observe a legitimate "none of the three" intermediate — the id provably never existed or was
fully deleted. A surviving sessions row is a repairable half-state and stays ``storage_unavailable``;
a fence alone is final, matching ``commit_local_session``'s own fence check.
"""

from __future__ import annotations

import json

import pytest

from persistence.authority.bindings import local_session_id
from persistence.core.errors import AuthorityRefusal
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence.sqlite.conversation._store.retirement import RETIRED_PREFIX
from tests.persistence_sqlite.authority.test_binding_local import (
    PROFILE, PRINCIPAL, SID, make_binding, reserved, seed)

GONE = str(local_session_id(PROFILE, PRINCIPAL, "req-gone"))  # well-formed id, zero trace


def _write(store, sql, *args):
    store.holder()._execute_write(lambda conn: conn.execute(sql, args))


def _delete_receipt(store, sid):
    _write(store, 'DELETE FROM state_meta WHERE key=?', POLICY_PREFIX + sid)


def _delete_row(store, sid):
    _write(store, 'DELETE FROM sessions WHERE id=?', sid)


def _mark_retired(store, sid):
    _write(store, 'INSERT INTO state_meta(key,value) VALUES(?,?)',
           RETIRED_PREFIX + sid, json.dumps({'retired_at': 1.0}))


def _reason(store, sid):
    with pytest.raises(AuthorityRefusal) as exc:
        store.bindings.receipt(sid)
    return exc.value.reason


# ── the final answers ─────────────────────────────────────────────────────────


def test_zero_trace_receipt_refuses_final_not_found(store):
    """The permanent hole of local-5b43: no receipt, no fence, no row. Nothing can ever
    bring this id back, so the answer must be final, not 'maybe later'."""
    seed(store)
    assert _reason(store, GONE) == 'not_found'


def test_retired_fence_refuses_final(store):
    """A fully retired session: fence present, receipt and row deleted with it. The same
    fence ``commit_local_session`` answers ``not_found`` on (:53-57): a tombstoned id is
    never restored."""
    seed(store, reserved(make_binding()))
    _mark_retired(store, SID)
    _delete_receipt(store, SID)
    _delete_row(store, SID)
    assert _reason(store, SID) == 'not_found'


def test_retired_fence_beside_a_row_refuses_final(store):
    """The fence is final by itself: a row recreated next to the tombstone still has no
    receipt to restore and the fence says this id is gone for good."""
    seed(store, reserved(make_binding()))
    _mark_retired(store, SID)
    _delete_receipt(store, SID)
    assert _reason(store, SID) == 'not_found'


def test_fence_reclaim_leaves_a_fully_deleted_id_final(store):
    """Once tombstones are reclaimed, a fully deleted session reads exactly like a
    never-created one: final too (this is how old holes age)."""
    seed(store, reserved(make_binding()))
    _delete_receipt(store, SID)
    _delete_row(store, SID)
    assert _reason(store, SID) == 'not_found'


# ── the transient answers (regression gates) ──────────────────────────────────


def test_half_deleted_row_keeps_the_refusal_transient(store):
    """The sessions row is still there: a half-delete may be repaired, and wake's contract
    keeps its retry budget for states that can clear."""
    seed(store, reserved(make_binding()))
    _delete_receipt(store, SID)
    assert _reason(store, SID) == 'storage_unavailable'


def test_stored_receipt_reads_unchanged(store):
    seed(store, reserved(make_binding()))
    assert store.bindings.receipt(SID).session_id == SID
