"""The admission ledger's transactions: admit, the row reads, claim and its return, settlement, cancellation, the
steering handoff, rehoming, retargeting, boot recovery and the operator's resolution of an unknown turn.

Each function takes the store holder and runs its statements inside one ``_execute_write`` or ``_read_ctx``. The
SQL-bearing checks the owner passes (the admission gate, the typed extras, the discarded-turn closer) arrive as typed
values and run at a fixed point inside that transaction; their bodies live in :mod:`._admission_owner`.
"""

from __future__ import annotations

import heapq
import json
import logging
import time
import uuid
from collections.abc import Mapping
from typing import Any, Literal

from persistence.authority.vocabulary import (
    ADMISSION_QUEUE_MAX, ADMITTED_REQUEST_CONFLICT, STEERING, admission_fingerprint, retry_input)
from persistence.authority.admissions import (
    SteerEvidence, SteerTransfers, check_batch, check_return_batch, merged_wait, raise_gate, wait_values, wait_view)
from persistence.core.errors import AuthorityRefusal

from .._schema import _delete_meta, _meta_row
from ..conversation._store.turn_clock import sync_turn_clock
from ._admission_owner import authorize_admission, close_discarded_turn
from ._queue_hold import add_held, held_requests, inherit_hold, release_hold, resume_hold
from ._runtime import (
    WAIT_PREFIX,
    _CANCEL_QUEUED,
    _admission,
    _epoch,
    _execution_rows,
    _json,
    _requeue_transfer,
    _retire_admission_workers,
    _row,
    _session,
    _text,
    _sqlite_payload_json,
    _sqlite_text,
    check_replaced_input,
    compact_result,
    encode_result,
    replacement_binding,
    retry_terminal_admission,
    settle_steer_transfers,
    steer_evidence_key,
    terminal_admission,
)

__all__ = [
    "_ANY_HEAD",
    "_canonical_chain",
    "admit_session_input",
    "cancel_session_input",
    "claim_session_input",
    "clear_session_wait",
    "find_session_admission",
    "get_session_admission",
    "hold_session_queue",
    "latest_session_admission",
    "list_session_admissions",
    "queue_hold",
    "read_session_wait",
    "record_session_wait",
    "recover_session_inputs",
    "rehome_queued_inputs",
    "release_session_queue_hold",
    "resolve_unknown_session_input",
    "retarget_local_automation",
    "return_session_claim",
    "revert_steer_input",
    "settle_session_input",
    "steer_session_input",
]


logger = logging.getLogger("hermes_state")


def admit_session_input(holder, *, epoch: int, principal_id: str, session_id: str,
                        request_id: str, payload: Mapping[str, Any], intent: str = 'queue',
                        gate=None, replaces=None, supersedes=None, api_target=None, rewrite=None,
                        hosted=None, fold=None, resumes_hold=False, inherits_hold_from=None,
                        hold_result=None) -> tuple[dict, bool]:
    """Admit input; ``(row, created)``. ``gate`` (the owner's ``GateRefusal``, or a callable answered here on every
    attempt) refuses a NEW write after the queue cap, then the typed extras run in the same write before the insert. Exact
    existing and terminal replays bypass both; ``replaces`` runs its replay check on the exact live replay. Only the
    write creating the row touches the queue hold: a held request this one replaces (``replaces``, ``supersedes``,
    ``fold``) or moves from (``inherits_hold_from``) holds this one, ``resumes_hold`` releases it; ``hold_result``
    receives that outcome from the same transaction."""
    for value in (principal_id, session_id, request_id):
        _text(value)
    if intent not in ('queue', 'steer', 'redirect'):
        raise AuthorityRefusal('invalid_params')
    stored_payload = _sqlite_payload_json(payload)
    if hold_result is not None:  # stamped only by the write that creates the row
        hold_result.held = hold_result.kept = False
    retired = retry_terminal_admission(holder, epoch=epoch, principal_id=principal_id, session_id=session_id,
        request_id=request_id, payload=payload, intent=intent)
    if retired is not None:
        return retired, False
    digest = admission_fingerprint(canonical_target=session_id, payload={'input': retry_input(json.loads(stored_payload)), 'intent': intent})
    def write(conn):
        if hold_result is not None:  # this attempt's outcome only: a retried write starts over
            hold_result.held = hold_result.kept = False
        _epoch(conn, epoch)
        _session(conn, session_id)
        old = conn.execute('''SELECT * FROM session_admissions
            WHERE principal_id=? AND target_session_id=? AND request_id=?''', (principal_id, session_id, request_id)).fetchone()
        if old is not None:
            if old['payload_digest'] != digest:
                raise AuthorityRefusal('admission_conflict', **ADMITTED_REQUEST_CONFLICT)
            if replaces is not None:
                check_replaced_input(conn, replaces.admission_id,
                                     replacement_binding(principal_id, session_id, request_id))
            return _row(old), False
        queued = conn.execute('''SELECT COUNT(*) FROM session_admissions WHERE target_session_id=?
            AND status='queued' ''', (session_id,)).fetchone()[0]
        # Main's cap holds in both states: a FIFO paused behind an unknown turn runs every accepted
        # input after Discard, so it must not grow without bound while nobody resolves it.
        if queued >= ADMISSION_QUEUE_MAX:
            logger.warning(
                'Admission refused (queue_full) for session %s: %d/%d queued (principal=%s)',
                session_id, queued, ADMISSION_QUEUE_MAX, principal_id,
            )
            raise AuthorityRefusal('queue_full')
        raise_gate(gate)
        authorize_admission(holder, conn, epoch=epoch, principal_id=principal_id, session_id=session_id,
                            request_id=request_id, replaces=replaces, supersedes=supersedes,
                            api_target=api_target, rewrite=rewrite, hosted=hosted, fold=fold)
        # Every way of replacing a held row holds its replacement: the replacement carries its input.
        for previous in (replaces and replaces.admission_id, supersedes, fold and fold.admission_id):
            if previous is not None:
                inherit_hold(conn, session_id, previous, request_id)
        if inherits_hold_from is not None and request_id in held_requests(conn, inherits_hold_from):
            add_held(conn, session_id, (request_id,))
        kept = resumes_hold and resume_hold(conn, session_id)
        if hold_result is not None:  # ``kept`` is the fence's decision: an empty stored hold says nothing of it
            hold_result.held, hold_result.kept = request_id in held_requests(conn, session_id), kept
        admission_id = uuid.uuid4().hex
        conn.execute('''INSERT INTO session_admissions(admission_id,request_id,principal_id,
            target_session_id,lineage_json,payload_json,payload_digest,intent,status,owner_epoch)
            VALUES(?,?,?,?,?,?,?,?,'queued',?)''',
            (admission_id, request_id, principal_id, session_id, json.dumps([session_id]), stored_payload, digest, intent, epoch))
        return _row(_admission(conn, admission_id)), True
    return holder._execute_write(write)


def get_session_admission(holder, *, admission_id: str) -> dict | None:
    with holder._read_ctx() as conn:
        row = conn.execute('SELECT * FROM session_admissions WHERE admission_id=?', (admission_id,)).fetchone()
        return _row(row if row is not None else terminal_admission(conn, admission_id))


def steer_evidence(holder, *, admission_id: str) -> SteerEvidence | None:
    """The delivery evidence an interrupted transfer settled with (``settle_steer_transfers``)."""
    with holder._read_ctx() as conn:
        saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (steer_evidence_key(admission_id),)).fetchone()
    return json.loads(saved[0]) if saved is not None else None


def find_session_admission(holder, *, principal_id: str, session_id: str, request_id: str) -> dict | None:
    """The admission at its exact durable identity: the UNIQUE (principal, target, request) key."""
    with holder._read_ctx() as conn:
        return _row(conn.execute('SELECT * FROM session_admissions WHERE principal_id=? AND target_session_id=? '
                                 'AND request_id=?', (principal_id, session_id, request_id)).fetchone())


def list_session_admissions(holder, *, session_id: str, pending_only: bool = True) -> list[dict]:
    with holder._read_ctx() as conn:
        # Pending is an explicit index-range IN, not ``!='terminal'``: a negated status cannot
        # bound the (target, status, seq) index, so every probe scanned the session's history.
        sql = ("SELECT * FROM session_admissions WHERE target_session_id=? "
               + ("AND status IN ('queued','started','unknown') " if pending_only else "") + "ORDER BY seq")
        return [_row(row) for row in conn.execute(sql, (session_id,))]


_ADMISSION_STATUSES = ('queued', 'started', 'unknown', 'terminal')  # the table's status CHECK


def latest_session_admission(holder, *, session_id: str, payload_marker: str, accept=None) -> dict | None:
    """The newest admission whose decoded payload holds the top-level key ``payload_marker`` (and passes ``accept``),
    stopping at the first match: a restored lane needs only its latest envelope, not the session's whole history. One
    newest-first stream per status, merged by ``seq``, so each walks the (target, status, seq) index with no sort."""
    sql = "SELECT * FROM session_admissions WHERE target_session_id=? AND status=? ORDER BY seq DESC"
    with holder._read_ctx() as conn:
        cursors = [conn.execute(sql, (session_id, status)) for status in _ADMISSION_STATUSES]
        try:
            rows = heapq.merge(*cursors, key=lambda row: row['seq'], reverse=True)
            return next((row for row in map(_row, rows)
                         if isinstance(row['payload'], dict) and payload_marker in row['payload']
                         and (accept is None or accept(row['payload']))), None)
        finally:
            for cursor in cursors:  # before the connection goes back to the pool
                cursor.close()


_ANY_HEAD = object()


def claim_session_input(holder, *, epoch: int, session_id: str, gate=None, head=_ANY_HEAD,
                        batch=()) -> dict[str, Any] | Literal[False] | None:
    """Claim the FIFO head. ``gate`` (the owner's ``GateRefusal``, or a callable answered here on every attempt)
    refuses right after the epoch fence. ``head`` is the admission id the caller's preclaim checks validated (None: it saw nothing queued); if
    the head is another row by the time this write runs, nothing is claimed and False tells the caller to re-read and
    validate the row that is now first. The claimed row carries ``queued_owner_epoch``, the ``owner_epoch`` it held
    while queued. ``batch`` is the exact ordered ids of the queued rows right after ``head`` that start with it at
    the same generation (one execution); a stale prefix claims nothing and answers False. The claimed head carries
    ``batch``, its siblings' claimed rows."""
    batch = check_batch(head if isinstance(head, str) else None, batch)
    def write(conn):
        _epoch(conn, epoch)
        raise_gate(gate)
        session = _session(conn, session_id)
        blocked = conn.execute("SELECT status FROM session_admissions WHERE target_session_id=? AND status IN ('started','unknown')", (session_id,)).fetchall()
        if any(row[0] == 'unknown' for row in blocked):
            raise AuthorityRefusal('unknown_execution')
        from ..workers._runtime_workers import worker_states
        workers = worker_states(conn, session_id)
        if 'unknown' in workers:
            raise AuthorityRefusal('unknown_execution')
        if blocked or workers:
            return None
        row = conn.execute("SELECT * FROM session_admissions WHERE target_session_id=? AND status='queued' "
                           "ORDER BY (intent='redirect') DESC, seq LIMIT 1", (session_id,)).fetchone()
        if head is not _ANY_HEAD and (row['admission_id'] if row is not None else None) != head:
            return False
        if row is None:
            return None
        siblings = []
        if batch:
            siblings = conn.execute("SELECT * FROM session_admissions WHERE target_session_id=? AND status='queued' "
                                    "AND seq>? ORDER BY seq LIMIT ?", (session_id, row['seq'], len(batch))).fetchall()
            if tuple(sibling['admission_id'] for sibling in siblings) != batch:
                return False
        # A person's Stop holds these rows until they resume the queue (``hold_session_queue``), across restarts.
        if held_requests(conn, session_id) & {member['request_id'] for member in (row, *siblings)}:
            raise AuthorityRefusal('queue_held')
        generation = session['runtime_generation'] + 1
        conn.execute('UPDATE sessions SET runtime_generation=? WHERE id=?', (generation, session_id))
        # The transcript high-water mark at the claim (``messages.id`` is AUTOINCREMENT across every
        # session): a row above it on this conversation was written by this turn, so settlement can
        # tell this turn's own failed-turn boundary from an earlier turn's (#134889 GW-21), and a
        # branch can stop the child strictly before the running turn's first row.
        mark = conn.execute('SELECT COALESCE(MAX(id), 0) FROM messages').fetchone()[0]
        started = []
        started_at = time.time()
        for member in (row, *siblings):
            changed = conn.execute("UPDATE session_admissions SET status='started',owner_epoch=?,generation=?,"
                                   "transcript_mark=?,started_at=? WHERE admission_id=? AND status='queued'",
                                   (epoch, generation, mark, started_at, member['admission_id']))
            if changed.rowcount != 1:
                raise AuthorityRefusal('stale_generation')
            claimed = _row(_admission(conn, member['admission_id']))
            claimed['queued_owner_epoch'] = member['owner_epoch']
            claimed['batch'] = ()
            started.append(claimed)
        # A fresh claim starts with no wait: a returned claim's generation is reused, so its record must not read on.
        _drop_wait(conn, *(member['admission_id'] for member in started))
        sync_turn_clock(conn, session_id)
        started[0]['batch'] = tuple(started[1:])
        return started[0]
    return holder._execute_write(write)


def hold_session_queue(holder, *, epoch: int, session_id: str, request_ids) -> frozenset[str]:
    request_ids = frozenset(request_ids)
    for value in request_ids:
        _text(value)
    def write(conn):
        _epoch(conn, epoch)
        _session(conn, session_id)
        return add_held(conn, session_id, request_ids)
    return holder._execute_write(write)


def release_session_queue_hold(holder, *, epoch: int, session_id: str) -> bool:
    def write(conn):
        _epoch(conn, epoch)
        return release_hold(conn, session_id)
    return holder._execute_write(write)


def queue_hold(holder, *, session_id: str) -> frozenset[str]:
    with holder._read_ctx() as conn:
        return held_requests(conn, session_id)


def return_session_claim(holder, *, epoch: int, admission_id: str, generation: int, queued_owner_epoch,
                         batch=None) -> dict:
    """Undo a claim whose turn never started: the claim's two updates reversed, so the ledger is the one a claim
    refused by its gate leaves. A row already queued with no generation is returned unchanged; otherwise the row
    must still be this owner's started claim at ``generation``, the session at ``generation``, with no worker and
    no steering transfer bound to the claim. Every other member of the execution goes back too, each with its
    ``batch[admission_id]`` queued owner epoch; ``batch`` must name exactly those members."""
    def write(conn):
        _epoch(conn, epoch)
        row = _admission(conn, admission_id)
        if row['status'] == 'queued' and row['generation'] is None:
            return _row(row)
        if (row['status'] != 'started' or row['owner_epoch'] != epoch
                or type(generation) is not int or row['generation'] != generation):
            raise AuthorityRefusal('stale_generation')
        session = _session(conn, row['target_session_id'])
        lineage = json.loads(row['lineage_json'])
        targets = list({row['target_session_id'], lineage[-1] if lineage else row['target_session_id']})
        if (session['runtime_generation'] != generation
                or conn.execute(f"SELECT 1 FROM worker_executions WHERE session_id IN ({','.join('?' * len(targets))}) "
                                "AND owner_epoch=? AND generation=? LIMIT 1", (*targets, epoch, generation)).fetchone()
                or conn.execute("SELECT 1 FROM session_admissions WHERE target_session_id=? AND status='terminal' "
                                "AND outcome=? AND owner_epoch=? AND generation=? LIMIT 1",
                                (row['target_session_id'], STEERING, epoch, generation)).fetchone()):
            raise AuthorityRefusal('stale_generation')
        others = [member for member in _execution_rows(conn, row) if member['admission_id'] != admission_id]
        if any(member['status'] != 'started' for member in others):
            raise AuthorityRefusal('stale_generation')
        check_return_batch((member['admission_id'] for member in others), batch)
        epochs = {**(batch or {}), admission_id: queued_owner_epoch}
        for member_id in (admission_id, *(member['admission_id'] for member in others)):
            member_epoch = epochs[member_id]
            conn.execute("UPDATE session_admissions SET status='queued',owner_epoch=?,generation=NULL,transcript_mark=NULL,"
                         "started_at=NULL WHERE admission_id=? AND status='started'", (member_epoch, member_id))
        conn.execute('UPDATE sessions SET runtime_generation=? WHERE id=?', (generation - 1, row['target_session_id']))
        _drop_wait(conn, admission_id, *(member['admission_id'] for member in others))
        sync_turn_clock(conn, row['target_session_id'])
        return _row(_admission(conn, admission_id))
    return holder._execute_write(write)


def settle_session_input(holder, *, epoch: int, admission_id: str, generation: int, outcome: str,
                         result: Mapping[str, Any] | None = None, _transfers: SteerTransfers | None = None, boundary=None) -> dict:
    """``boundary`` (a ``TurnBoundary``) closes the turn on its current transcript in this same write, before the
    result and the terminal status are stored; raising rolls the settlement back."""
    if outcome not in ('completed', 'interrupted', 'rejected', 'failed'):
        raise AuthorityRefusal('invalid_params')
    def write(conn):
        _epoch(conn, epoch)
        row = _current_claim(conn, epoch, admission_id, generation)
        members = _execution_rows(conn, row)
        _retire_admission_workers(conn, row, epoch)
        if boundary is not None:
            close_discarded_turn(holder, conn, row, boundary.notice, replace_after=boundary.replace_after,
                                 display_metadata=boundary.display_metadata)
        for member in members:
            if result is not None:
                _store_result(conn, member, result)
            conn.execute("UPDATE session_admissions SET status='terminal',outcome=? WHERE admission_id=?",
                         (outcome, member['admission_id']))
        _drop_wait(conn, *(member['admission_id'] for member in members))
        settle_steer_transfers(conn, epoch=epoch, generation=generation, transfers=_transfers, outcome=outcome)
        sync_turn_clock(conn, row['target_session_id'])
        conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (row['target_session_id'],))
        return _row(_admission(conn, admission_id))
    return holder._execute_write(write)


def _store_result(conn, row, result) -> None:
    """``result`` stored for ``row``: compacted against the row's own text, encoded, under its result key."""
    from ._runtime import RESULT_PREFIX
    encoded = _json(encode_result(compact_result(result, user_message=json.loads(row['payload_json']).get('text'))))
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                 (RESULT_PREFIX + row['admission_id'], _sqlite_text(encoded)))


def _current_claim(conn, epoch: int, admission_id: str, generation: int):
    """The admission row while ``(epoch, generation)`` is its live claim (``settle``'s fence), else ``stale_generation``."""
    row = _admission(conn, admission_id)
    session = _session(conn, row['target_session_id'])
    if (row['status'] != 'started' or row['owner_epoch'] != epoch
            or type(generation) is not int or row['generation'] != generation
            or session['runtime_generation'] != generation):
        raise AuthorityRefusal('stale_generation')
    return row


def _held_wait(conn, admission_id):
    row = _meta_row(conn, WAIT_PREFIX + admission_id)
    return None if row is None else json.loads(row[0])


def _drop_wait(conn, *admission_ids: str) -> None:
    _delete_meta(conn, *(WAIT_PREFIX + admission_id for admission_id in admission_ids))


def record_session_wait(holder, *, epoch: int, admission_id: str, generation: int,
                        first_observed_at: float, deadline_at: float):
    """``AdmissionRepository.record_wait``: evidence beside the claim, under ``settle``'s fence."""
    first, deadline = wait_values(first_observed_at, deadline_at)
    def write(conn):
        _epoch(conn, epoch)
        row = _current_claim(conn, epoch, admission_id, generation)
        record = merged_wait(_held_wait(conn, admission_id), epoch=epoch, generation=generation,
                             first=first, deadline=deadline)
        conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                     (WAIT_PREFIX + admission_id, _json(record)))
        return wait_view(admission_id, record, row['status'], row['owner_epoch'], row['generation'])
    # Evidence written from inside the live wait: a busy writer must not hold the turn for the full write budget.
    return holder._execute_write(write, patience_s=holder._ACTIVITY_WRITE_PATIENCE_S)


def clear_session_wait(holder, *, epoch: int, admission_id: str, generation: int) -> bool:
    """``AdmissionRepository.clear_wait``: only the caller's own fence's record goes."""
    def write(conn):
        _epoch(conn, epoch)
        held = _held_wait(conn, admission_id)
        if held is None or held.get('epoch') != epoch or held.get('generation') != generation:
            return False
        _drop_wait(conn, admission_id)
        return True
    # Run on every wait exit, Stop included; a record it leaves behind is dropped by settlement.
    return holder._execute_write(write, patience_s=holder._ACTIVITY_WRITE_PATIENCE_S)


def read_session_wait(holder, *, admission_id: str):
    """``AdmissionRepository.wait``: the record read against the row's current claim; writes nothing."""
    with holder._read_ctx() as conn:
        held = _held_wait(conn, admission_id)
        if held is None:
            return None
        row = conn.execute('SELECT status, owner_epoch, generation FROM session_admissions WHERE admission_id=?',
                           (admission_id,)).fetchone()
        return None if row is None else wait_view(admission_id, held, row[0], row[1], row[2])


def cancel_session_input(holder, *, epoch: int, admission_id: str) -> dict:
    def write(conn):
        _epoch(conn, epoch)
        row = _admission(conn, admission_id)
        if row['status'] == 'unknown':
            raise AuthorityRefusal('unknown_execution')
        # A steer in transfer reads as its running claim and settles with it: as started, not cancellable.
        if row['status'] == 'started' or row['outcome'] == STEERING:
            raise AuthorityRefusal('stale_generation')
        if row['status'] == 'queued':
            conn.execute(_CANCEL_QUEUED, (admission_id,))
        return _row(_admission(conn, admission_id))
    return holder._execute_write(write)


def steer_replayed(row) -> bool:
    """``row`` is a committed transfer (still in flight, or settled ``steered``): an exact retry of
    ``prompt.steer_queued`` replays it."""
    return row['status'] == 'terminal' and row['outcome'] in (STEERING, 'steered')


def steer_session_input(holder, *, epoch: int, admission_id: str, generation: int) -> tuple[dict, bool]:
    """Hand a still-queued admission to its FIFO's running claim: queued -> terminal ``steering``
    bound to ``generation`` in one write, only while ``generation`` is the started claim this owner
    holds, so the drain can never also claim it. ``(row, True)`` when this call committed the
    transfer, ``(row, False)`` for an exact retry of one already committed (never delivered twice)."""
    def write(conn):
        _epoch(conn, epoch)
        row = _admission(conn, admission_id)
        if steer_replayed(row):
            return _row(row), False
        if row['status'] != 'queued':
            raise AuthorityRefusal('admission_started')
        if type(generation) is not int or conn.execute(
                "SELECT 1 FROM session_admissions WHERE target_session_id=? AND status='started' "
                "AND owner_epoch=? AND generation=?", (row['target_session_id'], epoch, generation)).fetchone() is None:
            raise AuthorityRefusal('session_idle')
        conn.execute("UPDATE session_admissions SET status='terminal',outcome=?,owner_epoch=?,generation=? "
                     "WHERE admission_id=?", (STEERING, epoch, generation, admission_id))
        return _row(_admission(conn, admission_id)), True
    return holder._execute_write(write)


def revert_steer_input(holder, *, epoch: int, admission_id: str, generation: int) -> bool:
    """A transfer whose text never reached the claim's agent: the admission is queued again, in its
    original FIFO place (its ``seq``). False when the claim's settlement already decided it."""
    def write(conn):
        _epoch(conn, epoch)
        return _requeue_transfer(conn, admission_id=admission_id, epoch=epoch, generation=generation)
    return holder._execute_write(write)


def send_session_input_next(holder, *, epoch: int, admission_id: str) -> tuple[dict, bool]:
    """Give a still-queued admission the priority ``claim_session_input`` reads (``intent='redirect'``) and
    resume the queue a Stop held, in one write: ``(row, kept)``, ``kept`` as ``resume_hold`` answers it. The
    latest pick outranks every earlier redirect: it takes the first of their ``seq`` places and they move back
    one. The digest stays the submission's own, so an exact retry of that submit still replays this row."""
    def write(conn):
        _epoch(conn, epoch)
        row = _admission(conn, admission_id)
        if row['status'] != 'queued':
            raise AuthorityRefusal('admission_started')
        conn.execute("UPDATE session_admissions SET intent='redirect' WHERE admission_id=?", (admission_id,))
        places = conn.execute("SELECT seq, admission_id FROM session_admissions WHERE target_session_id=? "
                              "AND status='queued' AND intent='redirect' ORDER BY seq", (row['target_session_id'],)).fetchall()
        order = [admission_id, *(other for _, other in places if other != admission_id)]
        moves = [(place[0], moved) for place, moved in zip(places, order) if place[1] != moved]
        # ``seq`` is the primary key: free every place that changes hands before filling it.
        conn.executemany('UPDATE session_admissions SET seq=-seq WHERE admission_id=?', [(moved,) for _, moved in moves])
        conn.executemany('UPDATE session_admissions SET seq=? WHERE admission_id=?', moves)
        return _row(_admission(conn, admission_id)), resume_hold(conn, row['target_session_id'])
    return holder._execute_write(write)


def rehome_queued_inputs(holder, *, epoch: int, old_session_id: str, new_session_id: str,
                         principal_prefix: str) -> list[str]:
    """Re-target the old owner's still-queued ``principal_prefix*`` admissions onto
    ``new_session_id`` in one transaction (the compression-exhaustion auto-reset). Each row keeps
    its admission id, request id and seq, so FIFO order and retry dedupe survive; the digest is
    re-keyed to the new target, and a moved row a person's Stop held stays held on the new session.
    Nothing moves while the old FIFO holds an ``unknown`` row (the operator's to resume). Returns the
    moved admission ids in FIFO order."""
    for value in (old_session_id, new_session_id, principal_prefix):
        _text(value)
    def write(conn):
        _epoch(conn, epoch)
        _session(conn, new_session_id)
        if conn.execute("SELECT 1 FROM session_admissions WHERE target_session_id=? AND status='unknown'",
                        (old_session_id,)).fetchone():
            return []
        rows = conn.execute("SELECT * FROM session_admissions WHERE target_session_id=? AND status='queued' "
                            "AND substr(principal_id,1,?)=? ORDER BY seq",
                            (old_session_id, len(principal_prefix), principal_prefix)).fetchall()
        for row in rows:
            digest = admission_fingerprint(canonical_target=new_session_id, payload={
                'input': retry_input(json.loads(row['payload_json'])), 'intent': row['intent']})
            conn.execute("UPDATE session_admissions SET target_session_id=?,lineage_json=?,payload_digest=? "
                         "WHERE admission_id=? AND status='queued'",
                         (new_session_id, json.dumps([new_session_id]), digest, row['admission_id']))
        if rows:
            # A held row stays held where it moved: only a Resume or a person's new input releases it.
            add_held(conn, new_session_id, held_requests(conn, old_session_id) & {row['request_id'] for row in rows})
            for sid in (old_session_id, new_session_id):
                conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (sid,))
        return [row['admission_id'] for row in rows]
    return holder._execute_write(write)


def _store_payload(conn, session_id, row, payload):
    """Replace *row*'s payload and re-key its digest to it."""
    stored_payload = _sqlite_payload_json(payload)
    digest = admission_fingerprint(canonical_target=session_id, payload={
        'input': retry_input(json.loads(stored_payload)), 'intent': row['intent']})
    conn.execute('UPDATE session_admissions SET payload_json=?,payload_digest=? WHERE admission_id=?',
                 (stored_payload, digest, row['admission_id']))


def move_local_automation(conn, session_id, old_route, new_route):
    """A local conversation moved to *new_route*: its background results go with it. The drain accepts them
    under its route only, and a producer that offers one again is answered by the row it finds there, so
    the settled ones move too."""
    for row in conn.execute('SELECT * FROM session_admissions WHERE target_session_id=? AND principal_id=?',
                            (session_id, 'automation:' + old_route)).fetchall():
        payload = json.loads(row['payload_json'])
        descriptor = payload.get('local_automation_v1') if isinstance(payload, dict) else None
        if isinstance(descriptor, dict) and descriptor.get('route') == old_route:
            descriptor['route'] = new_route
            _store_payload(conn, session_id, row, payload)
        conn.execute('UPDATE session_admissions SET principal_id=? WHERE admission_id=?',
                     ('automation:' + new_route, row['admission_id']))


def retarget_local_automation(holder, *, epoch: int, session_id: str, principal_id: str,
                               old_targets, new_target: str) -> list[str]:
    """Point a LOCAL owner's still-queued ``principal_id`` automation rows (a Bot Chat's queued
    ``hermes peer dm`` turns, plugin and completion notices) that name a pre-reset transcript in
    ``old_targets`` at ``new_target``, in one transaction (the compression-exhaustion auto-reset).
    A LOCAL FIFO's owner is its receipt id and survives the reset; only the descriptor's ``target``
    goes stale, and the drain refuses a stale one (``admission_conflict``), pausing the FIFO for
    good. Admission id, request id and seq are kept; the digest is re-keyed to the new payload.
    Nothing moves behind an ``unknown`` head. Returns the retargeted admission ids in FIFO order."""
    for value in (session_id, principal_id, new_target, *old_targets):
        _text(value)
    old_targets = set(old_targets)

    def write(conn):
        _epoch(conn, epoch)
        _session(conn, new_target)
        if conn.execute("SELECT 1 FROM session_admissions WHERE target_session_id=? AND status='unknown'",
                        (session_id,)).fetchone():
            return []
        moved = []
        for row in conn.execute("SELECT * FROM session_admissions WHERE target_session_id=? AND status='queued' "
                                "AND principal_id=? ORDER BY seq", (session_id, principal_id)).fetchall():
            payload = json.loads(row['payload_json'])
            descriptor = payload.get('local_automation_v1') if isinstance(payload, dict) else None
            if not isinstance(descriptor, dict) or descriptor.get('target') not in old_targets:
                continue
            descriptor['target'] = new_target
            _store_payload(conn, session_id, row, payload)
            moved.append(row['admission_id'])
        if moved:
            conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (session_id,))
        return moved
    return holder._execute_write(write)


def recover_session_inputs(holder, *, epoch: int) -> int:
    """Never replay started work. Spare only the declared surviving worker for the same turn."""
    def write(conn):
        _epoch(conn, epoch)
        from ..workers._runtime_workers import retire_stale_children, transfer_detached_workers
        transfer_detached_workers(conn, epoch)
        retire_stale_children(conn, epoch)
        conn.execute("UPDATE worker_executions SET status='unknown' WHERE status!='terminal' "
                     "AND status IN ('registered','running') AND owner_epoch!=?", (epoch,))
        # A steer handed to a lost claim may or may not have reached its agent: never replayed.
        conn.execute("UPDATE session_admissions SET outcome='interrupted' WHERE status='terminal' AND outcome=? "
                     "AND owner_epoch!=?", (STEERING, epoch))
        lost = conn.execute("SELECT DISTINCT target_session_id FROM session_admissions "
                            "WHERE status!='terminal' AND status='started' AND owner_epoch!=?", (epoch,)).fetchall()
        marked = conn.execute("UPDATE session_admissions SET status='unknown' WHERE status!='terminal' "
                              "AND status='started' AND owner_epoch!=?", (epoch,)).rowcount
        for (session_id,) in lost:
            sync_turn_clock(conn, session_id)
        return marked
    return holder._execute_write(write)


def _canonical_chain(conn, session_id):
    # Same selector as the store's get_compression_chain, on OUR transaction connection.
    from ..conversation._store.compression import _CHAIN_STEP_SQL
    _session(conn, session_id)
    chain = [session_id]
    for _ in range(100):
        child = conn.execute(_CHAIN_STEP_SQL, (chain[-1],)).fetchone()
        if child is None:
            return chain
        if child['id'] in chain:
            raise AuthorityRefusal('admission_conflict')
        chain.append(child['id'])
    raise AuthorityRefusal('admission_conflict')


def resolve_unknown_session_input(holder, *, epoch: int, admission_id: str, generation: int,
                                  notice=None, _captured=None, owner_settle=False) -> dict:
    """Explicit operator acknowledgement; resolves uncertainty, never requeues it.

    The discarded turn's transcript boundary commits in this same write, so the FIFO can never advance past an
    unclosed lost turn; it carries ``notice`` unless the captured result commits.
    ``_captured=(outcome, stored_result)`` is the exact result this owner captured for the turn
    before its settlement write failed; it commits with the resolution (only for an ``unknown``
    row stamped by this same owner epoch), so the finished answer is not thrown away."""
    from ._runtime import RESULT_PREFIX
    def write(conn):
        _epoch(conn, epoch)
        row = _admission(conn, admission_id)
        if (not owner_settle and type(generation) is int and row['generation'] == generation and row['status'] == 'terminal'
                and (row['outcome'] == 'interrupted' or conn.execute(
                    'SELECT 1 FROM state_meta WHERE key=?', (RESULT_PREFIX + admission_id,)).fetchone())):
            return _row(row)
        if type(generation) is not int or row['status'] != 'unknown' or row['generation'] != generation:
            raise AuthorityRefusal('stale_generation')
        from ..workers._runtime_workers import detached_hold_for_admission
        members = [member for member in _execution_rows(conn, row) if member['status'] == 'unknown']
        # The hold is keyed on the group's head: a sibling's id must not resolve the held group.
        if any(detached_hold_for_admission(conn, member['admission_id']) is not None for member in members):
            raise AuthorityRefusal('unknown_execution', detail='detached_worker_unverified')
        outcome = 'interrupted'
        if _captured is not None and row['owner_epoch'] == epoch:
            outcome, stored = _captured
            if outcome not in ('completed', 'interrupted', 'failed'):
                raise AuthorityRefusal('invalid_params')
            for member in members:
                _store_result(conn, member, stored)
        # ``notice`` says the turn was interrupted: never beside a captured result this resolution commits.
        close_discarded_turn(holder, conn, row, None if (
            _captured is not None and row['owner_epoch'] == epoch) else notice)
        _retire_admission_workers(conn, row, row['owner_epoch'])
        for member in members:
            conn.execute("UPDATE session_admissions SET status='terminal',outcome=? WHERE admission_id=?",
                         (outcome, member['admission_id']))
        _drop_wait(conn, *(member['admission_id'] for member in members))
        sync_turn_clock(conn, row['target_session_id'])  # its worker may have stamped a clock while it was unknown
        conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (row['target_session_id'],))
        return _row(_admission(conn, admission_id))
    return holder._execute_write(write)
