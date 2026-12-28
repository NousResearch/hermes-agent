"""Transcript mutation guards evaluated on the writer connection of the transaction that publishes or rewrites a
target, the delete target walk and its footprint, the row probes and continuation clauses they use, and the
gateway's history-mount check."""

import time

from persistence.core.errors import AuthorityRefusal

from .._schema_ddl import _non_continuation_child_sql


_ENDED_ROW_SQL = "SELECT ended_at, end_reason FROM sessions WHERE id = ?"


def _ended_by_compression(row) -> bool:
    return row is not None and row["ended_at"] is not None and row["end_reason"] == "compression"


def require_not_executing(conn, session_ids):
    """Refuse while a turn is running (or its outcome is unknown) on any of ``session_ids``.
    Queued admissions are allowed: a follower waits on the logical owner and simply runs
    against whatever physical target the mutation publishes. Workers have no queued state
    (registered/running/unknown are all live), so any non-terminal worker is executing."""
    for sid in session_ids:
        admissions = conn.execute("SELECT status FROM session_admissions WHERE target_session_id=? AND status IN ('started','unknown')", (sid,)).fetchall()
        workers = conn.execute("SELECT status FROM worker_executions WHERE session_id=? AND status IN ('registered','running','unknown')", (sid,)).fetchall()
        states = {row[0] for row in [*admissions, *workers]}
        if 'unknown' in states:
            raise AuthorityRefusal('unknown_execution')
        if states:
            raise AuthorityRefusal('session_busy')


def _require_transcript_unleased(holder, conn, sid):
    # A logical owner closed by compression is an ancestor, not a transcript
    # target; its live successor (also in session_ids) carries the lease/lock.
    if _ended_by_compression(conn.execute(_ENDED_ROW_SQL, (sid,)).fetchone()):
        return
    from ..conversation._store.messages import _check_transcript_write_guards
    _check_transcript_write_guards(holder, conn, sid, None,
        reject_active_turn_lease=True, reject_active_compression_lock=True)


def require_target_advanceable(holder, conn, session_ids):
    """Fence for writes that publish a new physical target (reset, compress, model):
    refuse executing/unknown work and live transcript leases, never a queued follower,
    which waits on the logical owner and runs against whatever target is published."""
    require_not_executing(conn, session_ids)
    for sid in session_ids:
        _require_transcript_unleased(holder, conn, sid)


def require_idle(holder, conn, session_ids):
    for sid in session_ids:
        admissions = conn.execute("SELECT status FROM session_admissions WHERE target_session_id=? AND status IN ('queued','started','unknown')", (sid,)).fetchall()
        workers = conn.execute("SELECT status FROM worker_executions WHERE session_id=? AND status IN ('registered','running','unknown')", (sid,)).fetchall()
        states = {row[0] for row in [*admissions, *workers]}
        if 'unknown' in states:
            raise AuthorityRefusal('unknown_execution')
        if states:
            raise AuthorityRefusal('session_busy')
        _require_transcript_unleased(holder, conn, sid)


def require_branchable(holder, conn, session_ids):
    """Fence for a branch: an in-flight turn does not refuse it, because the child copies a prefix
    that ends before that turn (``_mutation_publish._branch_boundary``). What still cannot be copied is a turn whose
    outcome is unknown and a session a compression is rewriting (its summary would race the row
    selection); a live turn lease is the running turn's and is allowed."""
    for sid in session_ids:
        admissions = conn.execute("SELECT status FROM session_admissions WHERE target_session_id=? AND status IN ('started','unknown')", (sid,)).fetchall()
        workers = conn.execute("SELECT status FROM worker_executions WHERE session_id=? AND status IN ('registered','running','unknown')", (sid,)).fetchall()
        if any(row[0] == 'unknown' for row in [*admissions, *workers]):
            raise AuthorityRefusal('unknown_execution')
    for sid in session_ids:
        if _ended_by_compression(conn.execute(_ENDED_ROW_SQL, (sid,)).fetchone()):
            continue
        from ..conversation._store.messages import _check_transcript_write_guards
        _check_transcript_write_guards(holder, conn, sid, None,
            reject_active_turn_lease=False, reject_active_compression_lock=True)


def has_active_branch_turn(holder, conn, session_ids) -> bool:
    """Whether a turn has written its first row on any of ``session_ids``: a ``started`` admission, a
    live worker, or a turn lease the transcript guards would treat as active (same table, key walk
    and staleness rule as :func:`..conversation._store.messages._check_transcript_write_guards`).
    A ``queued`` admission is not one: it waits behind the head and has written no row, so the branch
    copies the whole transcript. A compression-ended segment is not the live target; its successor
    carries the lease."""
    for sid in session_ids:
        for sql in ("SELECT 1 FROM session_admissions WHERE target_session_id=? AND status='started' LIMIT 1",
                    "SELECT 1 FROM worker_executions WHERE session_id=? AND status IN ('registered','running') LIMIT 1"):
            if conn.execute(sql, (sid,)).fetchone() is not None:
                return True
    from ..conversation._store.compression import _session_turn_lease_key_on_conn
    from ..conversation._store.messages_sql import _TURN_LEASE_ROW_SQL, _stale_holder
    now = time.time()
    for sid in session_ids:
        if _ended_by_compression(conn.execute(_ENDED_ROW_SQL, (sid,)).fetchone()):
            continue
        lease = conn.execute(_TURN_LEASE_ROW_SQL,
                             (_session_turn_lease_key_on_conn(holder, conn, sid),)).fetchone()
        if lease is not None and not _stale_holder(lease, now):
            return True
    return False


def active_turn_transcript_mark(conn, session_ids) -> int | None:
    """The claim's ``transcript_mark`` for a started turn on ``session_ids``, or ``None``.

    The mark is ``messages.id``'s high-water value at the instant the turn started (``claim``), so
    every row that turn writes is above it and ``MAX(id) <= mark`` is the transcript exactly as it
    stood before the turn: no interim answer, hidden row or mid-turn compaction summary can widen a
    branch. ``None`` when the active turn holds only a lease (no admission: the legacy TUI/CLI path)
    or predates the recorded mark; the boundary then falls back to row classification."""
    marks = [row[0] for sid in session_ids for row in
             conn.execute("SELECT transcript_mark FROM session_admissions WHERE target_session_id=? "
                          "AND status='started' AND transcript_mark IS NOT NULL", (sid,))]
    return min(marks) if marks else None


def _continuation_edges(conn, sid):
    """One both-direction compression step from *sid*: its continuation children and its
    compression parent. Fork markers are matched against the edge's parent id (the
    ``_non_continuation_child_sql`` rule), never by presence: a continuation copies its parent's
    ``model_config``, so an inherited ``_branched_from``/``_delegate_from`` naming an older row
    does not make it a fork, and a delegate's continuation published by a canonical ``compress``
    carries no marker at all."""
    edge = _non_continuation_child_sql('child.', 'parent.id')
    rows = conn.execute(
        'SELECT child.id FROM sessions parent JOIN sessions child ON child.parent_session_id=parent.id '
        "WHERE parent.id=? AND parent.end_reason='compression'\n" + edge
        + ' UNION SELECT parent.id FROM sessions child JOIN sessions parent ON parent.id=child.parent_session_id '
        "WHERE child.id=? AND parent.end_reason='compression'\n" + edge, (sid, sid)).fetchall()
    return [row[0] for row in rows]


def delete_targets(conn, session_id, rule=None):
    from ..conversation._store.sessions import _collect_delegate_child_ids
    import json
    from ..conversation._store.compression import _CHAIN_CAP
    from ..conversation._store.local import POLICY_PREFIX
    from ..conversation._store.local_lineage import earlier_chat_segments, validate_local_lineage
    from ..conversation._store.local import delete_lineage_owner, recovered_local_lineage
    targets = {session_id}
    # A reset/compression segment of a local conversation is that conversation: the listing
    # shows one row for it, so its delete takes the creation id (policy, FIFO) and every segment,
    # or refuses when which segments those are cannot be established (``delete_lineage_owner``).
    owner = delete_lineage_owner(conn, session_id)
    targets.add(owner)
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?',
                         (POLICY_PREFIX + owner,)).fetchone()
    if saved is not None:
        # A receipt that does not decode to its shape (bad JSON, `{}`, `[]`, missing or mistyped
        # fields) leaves its lineage unknown, so which segments go with it is unknown too.
        try:
            receipt = json.loads(saved[0])
            if not isinstance(receipt, dict):
                raise TypeError('local receipt is not an object')
            validate_local_lineage(conn, receipt)
            lineage = receipt.get('lineage', [session_id])
        except AuthorityRefusal:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise AuthorityRefusal('storage_unavailable') from exc
        targets.update(lineage)
    else:
        # A local chat whose receipt is gone (#155582): its verified ``/new`` and compression segments, from the rows.
        lineage = recovered_local_lineage(conn, owner)
        targets.update(lineage or ())
    local_chat = saved is not None or lineage is not None
    # Canonical admissions bind to the compression root for every producer, not only
    # local receipts: every physical continuation of a target goes with it, or the next
    # message on the route re-admits the "deleted" conversation through the surviving child.
    # The walk also runs BACKWARD to the root (#57543): a sidebar row carries the chain tip's
    # id, and a surviving root re-projects as the "deleted" conversation on the next reload.
    # Every walked row must belong to its anchor's principal domain: only the requested row was
    # authorized, so a parent link into another principal's chain (an imported or forged edge)
    # stops the walk instead of deleting their conversation. A delegate subtree is the parent's
    # by construction and anchors its own chain (a continuation copies the delegate's route).
    # Delegates and continuations close over each other to a fixed point: a compressed
    # delegate's continuation (and its queued work) goes with it, or require_idle never sees it
    # and the delete orphans it.
    from ._binding_history import same_history_owner
    anchor = dict.fromkeys(targets, session_id)
    frontier = list(targets)
    for _ in range(_CHAIN_CAP):
        found = {}
        for sid in frontier:
            for nxt in _continuation_edges(conn, sid):
                if nxt not in targets and nxt not in found and same_history_owner(conn, anchor[sid], nxt, rule):
                    found[nxt] = anchor[sid]
        for sid in _collect_delegate_child_ids(conn, frontier):
            if sid not in targets:
                found.setdefault(sid, sid)
        if not found:
            break
        anchor.update(found)
        targets.update(found)
        frontier = list(found)
    # A local chat's earlier segments (the rows an older version's compactions split off before it had a receipt) go
    # with it. One the owner walk could not prove the actor's would be left behind, so the delete refuses instead.
    if local_chat and any(sid not in targets for sid in earlier_chat_segments(conn, owner, None)):
        raise AuthorityRefusal('permission_denied', field='session_id',
                               detail='an earlier segment of this chat is not provably yours')
    return [session_id, *sorted(targets - {session_id})]


def delete_footprint(holder, session_id, owner=None):
    """``(targets, children)`` in one read: the delete walk of *session_id* and every row whose parent is a target."""
    with holder._read_ctx() as conn:
        targets = delete_targets(conn, session_id, owner)
        children = conn.execute(f"SELECT id FROM sessions WHERE parent_session_id IN ({','.join('?' * len(targets))})",
                                targets).fetchall()
    return targets, [row[0] for row in children]
