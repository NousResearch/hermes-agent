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
import uuid
from collections.abc import Mapping
from typing import Any, Literal

from persistence.authority.vocabulary import (
    ADMISSION_QUEUE_MAX, ADMITTED_REQUEST_CONFLICT, STEERING, admission_fingerprint, retry_input)
from persistence.authority.admissions import check_batch, check_return_batch, raise_gate
from persistence.core.errors import AuthorityRefusal

from ._admission_owner import authorize_admission, close_discarded_turn
from ._runtime import (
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
    terminal_admission,
)

__all__ = [
    "_ANY_HEAD",
    "_canonical_chain",
    "admit_session_input",
    "cancel_session_input",
    "claim_session_input",
    "find_session_admission",
    "get_session_admission",
    "latest_session_admission",
    "list_session_admissions",
    "recover_session_inputs",
    "rehome_queued_inputs",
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
                        hosted=None, fold=None) -> tuple[dict, bool]:
    """Admit input; ``(row, created)``. ``gate`` (the owner's ``GateRefusal``, or a callable answered here on every
    attempt) refuses a NEW write after the queue cap, then the typed extras run in the same write before the insert. Exact
    existing and terminal replays bypass both; ``replaces`` runs its replay check on the exact live replay."""
    for value in (principal_id, session_id, request_id):
        _text(value)
    if intent not in ('queue', 'steer', 'redirect'):
        raise AuthorityRefusal('invalid_params')
    stored_payload = _sqlite_payload_json(payload)
    retired = retry_terminal_admission(holder, epoch=epoch, principal_id=principal_id, session_id=session_id,
        request_id=request_id, payload=payload, intent=intent)
    if retired is not None:
        return retired, False
    digest = admission_fingerprint(canonical_target=session_id, payload={'input': retry_input(json.loads(stored_payload)), 'intent': intent})
    def write(conn):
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


def latest_session_admission(holder, *, session_id: str, payload_marker: str) -> dict | None:
    """The newest admission whose decoded payload holds the top-level key ``payload_marker``, stopping at the first
    match: a restored lane needs only its latest envelope, not the session's whole history. One newest-first stream
    per status, merged by ``seq``, so each walks the (target, status, seq) index with no sort."""
    sql = "SELECT * FROM session_admissions WHERE target_session_id=? AND status=? ORDER BY seq DESC"
    with holder._read_ctx() as conn:
        cursors = [conn.execute(sql, (session_id, status)) for status in _ADMISSION_STATUSES]
        try:
            rows = heapq.merge(*cursors, key=lambda row: row['seq'], reverse=True)
            return next((row for row in map(_row, rows)
                         if isinstance(row['payload'], dict) and payload_marker in row['payload']), None)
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
        generation = session['runtime_generation'] + 1
        conn.execute('UPDATE sessions SET runtime_generation=? WHERE id=?', (generation, session_id))
        # The transcript high-water mark at the claim (``messages.id`` is AUTOINCREMENT across every
        # session): a row above it on this conversation was written by this turn, so settlement can
        # tell this turn's own failed-turn boundary from an earlier turn's (#134889 GW-21), and a
        # branch can stop the child strictly before the running turn's first row.
        mark = conn.execute('SELECT COALESCE(MAX(id), 0) FROM messages').fetchone()[0]
        started = []
        for member in (row, *siblings):
            changed = conn.execute("UPDATE session_admissions SET status='started',owner_epoch=?,generation=?,"
                                   "transcript_mark=? WHERE admission_id=? AND status='queued'",
                                   (epoch, generation, mark, member['admission_id']))
            if changed.rowcount != 1:
                raise AuthorityRefusal('stale_generation')
            claimed = _row(_admission(conn, member['admission_id']))
            claimed['queued_owner_epoch'] = member['owner_epoch']
            claimed['batch'] = ()
            started.append(claimed)
        started[0]['batch'] = tuple(started[1:])
        return started[0]
    return holder._execute_write(write)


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
            conn.execute("UPDATE session_admissions SET status='queued',owner_epoch=?,generation=NULL,transcript_mark=NULL "
                         "WHERE admission_id=? AND status='started'", (member_epoch, member_id))
        conn.execute('UPDATE sessions SET runtime_generation=? WHERE id=?', (generation - 1, row['target_session_id']))
        return _row(_admission(conn, admission_id))
    return holder._execute_write(write)


def settle_session_input(holder, *, epoch: int, admission_id: str, generation: int, outcome: str,
                         result: Mapping[str, Any] | None = None, _transfers=None, boundary=None) -> dict:
    """``boundary`` (a ``TurnBoundary``) closes the turn on its current transcript in this same write, before the
    result and the terminal status are stored; raising rolls the settlement back."""
    if outcome not in ('completed', 'interrupted', 'rejected', 'failed'):
        raise AuthorityRefusal('invalid_params')
    def write(conn):
        _epoch(conn, epoch)
        row = _admission(conn, admission_id)
        session = _session(conn, row['target_session_id'])
        if (row['status'] != 'started' or row['owner_epoch'] != epoch
                or type(generation) is not int or row['generation'] != generation
                or session['runtime_generation'] != generation):
            raise AuthorityRefusal('stale_generation')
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
        settle_steer_transfers(conn, epoch=epoch, generation=generation, transfers=_transfers, outcome=outcome)
        conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (row['target_session_id'],))
        return _row(_admission(conn, admission_id))
    return holder._execute_write(write)


def _store_result(conn, row, result) -> None:
    """``result`` stored for ``row``: compacted against the row's own text, encoded, under its result key."""
    from ._runtime import RESULT_PREFIX
    encoded = _json(encode_result(compact_result(result, user_message=json.loads(row['payload_json']).get('text'))))
    conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                 (RESULT_PREFIX + row['admission_id'], _sqlite_text(encoded)))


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


def rehome_queued_inputs(holder, *, epoch: int, old_session_id: str, new_session_id: str,
                         principal_prefix: str) -> list[str]:
    """Re-target the old owner's still-queued ``principal_prefix*`` admissions onto
    ``new_session_id`` in one transaction (the compression-exhaustion auto-reset). Each row keeps
    its admission id, request id and seq, so FIFO order and retry dedupe survive; the digest is
    re-keyed to the new target. Nothing moves while the old FIFO holds an ``unknown`` row (the
    operator's to resume). Returns the moved admission ids in FIFO order."""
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
            for sid in (old_session_id, new_session_id):
                conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (sid,))
        return [row['admission_id'] for row in rows]
    return holder._execute_write(write)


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
            stored_payload = _sqlite_payload_json(payload)
            digest = admission_fingerprint(canonical_target=session_id, payload={
                'input': retry_input(json.loads(stored_payload)), 'intent': row['intent']})
            conn.execute("UPDATE session_admissions SET payload_json=?,payload_digest=? WHERE admission_id=? AND status='queued'",
                         (stored_payload, digest, row['admission_id']))
            moved.append(row['admission_id'])
        if moved:
            conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (session_id,))
        return moved
    return holder._execute_write(write)


def recover_session_inputs(holder, *, epoch: int) -> int:
    """Never replay started work. Live worker adoption is a separate explicit operation."""
    def write(conn):
        _epoch(conn, epoch)
        from ..workers._runtime_workers import retire_stale_children
        retire_stale_children(conn, epoch)
        conn.execute("UPDATE worker_executions SET status='unknown' WHERE status IN ('registered','running') AND owner_epoch!=?", (epoch,))
        # A steer handed to a lost claim may or may not have reached its agent: never replayed.
        conn.execute("UPDATE session_admissions SET outcome='interrupted' WHERE status='terminal' AND outcome=? "
                     "AND owner_epoch!=?", (STEERING, epoch))
        return conn.execute("UPDATE session_admissions SET status='unknown' WHERE status='started' AND owner_epoch!=?", (epoch,)).rowcount
    return holder._execute_write(write)


def _turn_ids(row, payload):
    """The ids a turn's own user row is stored under (``platform_message_id``): the admission id an
    authority turn persists, the platform's inbound message id a native turn persists, or the
    producer identity a local automation turn (a delegation result, a process exit) persists."""
    event = (payload.get('native_text_v1') or {}).get('event') or {}
    automation = (payload.get('local_automation_v1') or {}).get('identity')
    return [str(i) for i in (row['admission_id'], event.get('message_id'), automation) if i]


def lost_turn_progress(conn, members, targets):
    """``(stored, finished)`` of a lost turn (``members``: its ``(row, payload)`` pairs, more than one for
    a grouped claim) by its own identity, never by text: whether its user row reached the transcript, and whether a final reply (an assistant row with no tool call) is the last
    thing stored after it. A finished turn lost only its commit or delivery: regenerating it would
    answer twice. A typed row (``display_kind``: the shutdown's failed-turn notice, a timeline card)
    is machinery, never the turn's answer, and so is the partial reply or interrupt banner the
    interrupted agent closed its turn with (``finish_reason='interrupted'``). A reply hidden only until
    its silence verdict settles (``pending_silence_turn``) is the answer."""
    ids = [i for row, payload in members for i in _turn_ids(row, payload)]
    marks = ','.join('?' * len(targets))
    first = conn.execute(f"SELECT MIN(id) FROM messages WHERE session_id IN ({marks}) AND role='user' "
                         f"AND platform_message_id IN ({','.join('?' * len(ids))})", (*targets, *ids)).fetchone()[0]
    if first is None:
        return False, False
    last = conn.execute(f"SELECT role, tool_calls, content, display_kind, display_metadata, finish_reason FROM messages "
                        f"WHERE session_id IN ({marks}) AND id > ? "
                        "AND role IN ('user','assistant','tool') ORDER BY id DESC LIMIT 1", (*targets, first)).fetchone()
    held = last is not None and 'pending_silence_turn' in json.loads(last['display_metadata'] or '{}')
    finished = (last is not None and last['role'] == 'assistant' and not last['tool_calls']
                and (held or not last['display_kind']) and last['finish_reason'] != 'interrupted'
                and bool((last['content'] or '').strip()))
    return True, finished


def resume_lost_session_inputs(holder, *, epoch: int, cutoff: float, max_attempts: int, skip_principals=(),
                               skip_sessions=(), skip_admissions=()) -> list[str]:
    """Queue each turn a dead process left ``unknown`` again, in its own FIFO place (its ``seq``),
    marked ``crash_resume_v1`` so its execution runs a recovery turn instead of the request again.

    Only a fresh turn (its conversation was active at or after ``cutoff``) with resume attempts
    left; a resumed turn that dies again counts one more attempt. A Kanban card attempt (its
    dispatcher owns retries), ``skip_principals`` (cron), rows on ``skip_sessions`` (closed by
    their person) and ``skip_admissions`` (stopped by their person) keep the fence, and so does a
    turn whose final reply is already stored (``lost_turn_progress``). The marker records whether the
    turn's own request row was stored, so the recovery turn never guesses it from text.

    A grouped claim is one execution, so its members are requeued, or keep the fence, together; the
    marker's ``batch`` (its head's id) makes the next claim take exactly them again. Returns the ids
    requeued."""
    def fenced(row, payload):
        return (row['principal_id'] in skip_principals or row['target_session_id'] in skip_sessions
                or row['admission_id'] in skip_admissions or 'kanban_card_v1' in payload)

    def write(conn):
        _epoch(conn, epoch)
        resumed, executions = [], {}
        for row in conn.execute("SELECT * FROM session_admissions WHERE status='unknown' ORDER BY seq").fetchall():
            executions.setdefault((row['target_session_id'], row['owner_epoch'], row['generation']), []).append(
                (row, json.loads(row['payload_json'])))
        for members in executions.values():
            if any(fenced(row, payload) for row, payload in members):
                continue
            head = members[0][0]
            attempt = max(int((payload.get('crash_resume_v1') or {}).get('attempt') or 0) for _row, payload in members)
            targets = list({sid for row, _payload in members
                            for sid in (row['target_session_id'], *json.loads(row['lineage_json']))})
            last = conn.execute(f"SELECT MAX(timestamp) FROM messages WHERE session_id IN ({','.join('?' * len(targets))})",
                                targets).fetchone()[0]
            if attempt >= max_attempts or last is None or last < cutoff:
                continue
            stored, finished = lost_turn_progress(conn, members, targets)
            if finished:
                continue
            marker = {'attempt': attempt + 1, 'stored': stored}
            if len(members) > 1:
                marker['batch'] = head['admission_id']
            _retire_admission_workers(conn, head, head['owner_epoch'])
            for row, payload in members:
                # The digest stays: an exact retry of the original request still maps to this row.
                conn.execute("UPDATE session_admissions SET status='queued',outcome=NULL,owner_epoch=?,generation=NULL,"
                             "payload_json=? WHERE admission_id=? AND status='unknown'",
                             (epoch, _sqlite_payload_json({**payload, 'crash_resume_v1': marker}), row['admission_id']))
                resumed.append(row['admission_id'])
            conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (head['target_session_id'],))
        return resumed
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
                                  notice=None, _captured=None) -> dict:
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
        if (type(generation) is int and row['generation'] == generation and row['status'] == 'terminal'
                and (row['outcome'] == 'interrupted' or conn.execute(
                    'SELECT 1 FROM state_meta WHERE key=?', (RESULT_PREFIX + admission_id,)).fetchone())):
            return _row(row)
        if type(generation) is not int or row['status'] != 'unknown' or row['generation'] != generation:
            raise AuthorityRefusal('stale_generation')
        outcome = 'interrupted'
        members = [member for member in _execution_rows(conn, row) if member['status'] == 'unknown']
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
        conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (row['target_session_id'],))
        return _row(_admission(conn, admission_id))
    return holder._execute_write(write)
