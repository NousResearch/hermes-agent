"""Detached work owned by one authenticated room member admission."""

from contextlib import contextmanager
from functools import partial
import hashlib
import json
import logging
import math
import os
import re
import time
import uuid

from agent.completion_notices.ownership import CompletionOwner, owner_scope
from agent.redact import redact_terminal_output
from gateway.config import Platform
from gateway.session_persistence import authority_persistence
from gateway.status import get_process_start_time
from persistence.authority.completion_ownership import AdmissionCompletion, MAX_ROOM_CHILDREN, PUBLIC_STATES, bounded_result
from persistence.authority.coordination import OwnerStamp
from persistence.core.errors import AuthorityRefusal, STORE_FAILURES
from persistence_assembly import open_persistence

logger = logging.getLogger(__name__)
_COHORT_BYTES = 32768
_CHILD_FIELDS = frozenset({'id', 'status', 'started_at', 'completed_at'})
_CHILD_ID_RE = re.compile(r'child-[0-9a-f]{24}')


def _admission_owner(authority, ref, row):
    payload = row['payload']
    peer_dispatch = (payload.get('api_turn_v1') or {}).get('settings', {}).get('room_dispatch') or {}
    peer_room = row.get('principal_id') == 'api' and bool(peer_dispatch.get('thread_id'))
    local_room = isinstance(row.get('request_id'), str) and row['request_id'].startswith('hosted:')
    if not (peer_room or local_room):
        return None
    source = authority.sessions[ref.session_id].source
    # Both receipts are private producers. The authority reauthorizes the exact hosted
    # task before claim, and only a verified room grant can supply API room settings.
    if ((source.platform == Platform.API_SERVER and peer_room)
            or (source.platform == Platform.LOCAL and local_room)):
        admission = AdmissionCompletion(ref.session_id, row['admission_id'], row['generation'])
        return CompletionOwner(admission, partial(_reserve_process, authority_persistence(authority).scope, admission))
    return None


def admission_scope(authority, ref, row):
    return owner_scope(_admission_owner(authority, ref, row))


@contextmanager
def _reserve_process(scope, admission, process_id):
    """Spend a receipt before the subprocess can run or exit. Withdraw a refused launch."""
    pid = os.getpid()
    registration_id = uuid.uuid4().hex
    with open_persistence(scope) as store:
        store.coordination.record_delegation_dispatch(
            delegation_id=process_id, origin_session='', origin_ui_session_id='',
            parent_session_id=admission.session_id, dispatched_at=time.time(),
            owner=OwnerStamp(pid=pid, started_at=get_process_start_time(pid)),
            task={'kind': 'process', 'registration_id': registration_id}, completion_owner=admission)
    launched = False
    try:
        yield partial(_finish_process, scope, process_id)
        launched = True
    finally:
        if not launched:
            with open_persistence(scope) as store:
                store.coordination.delete_unscheduled_delegation(delegation_id=process_id, registration_id=registration_id)


def _finish_process(scope, process_id, event):
    exit_code = event['exit_code']
    if event['completion_reason'] == 'killed':
        state, heading = 'interrupted', 'Background process was stopped.'
    elif exit_code is None:
        state, heading = 'unknown', 'Background process exited without a recorded exit code.'
    else:
        state = 'completed' if exit_code == 0 else 'error'
        heading = f'Background process exited with code {exit_code}.'
    output = redact_terminal_output(event['output'], event['command'], force=True)
    if event.get('output_cut'):
        heading += ' Output tail follows.'
    result = {'status': state, 'summary': bounded_result(heading + ('\n' + output if output else ''))}
    try:
        with open_persistence(scope) as store:
            store.coordination.record_delegation_completion(
                delegation_id=process_id, state=state, completed_at=time.time(),
                event=result, result=result, delivery="delivered")
    except STORE_FAILURES:
        # Never substitute an ordinary completion. The owner-death sweep can still
        # report an unknown outcome from the running receipt.
        logger.exception("Could not retain completion for process %s", process_id)


def describe(store, *, session_id, admission_id):
    rows = store.coordination.room_delegations(session_id=session_id, admission_id=admission_id)
    if not rows:
        return None
    return {'delegation_ids': [row[0] for row in rows], 'ready': all(row[1] for row in rows)}


def completion_context(store, *, session_id, admission_id, delegation_ids):
    rows = store.coordination.room_delegations(session_id=session_id, admission_id=admission_id, results=True)
    if not rows or [row[0] for row in rows] != delegation_ids or not all(row[1] for row in rows):
        raise AuthorityRefusal('invalid_params', field='delegation_ids')
    # Give every sibling space, measuring the escaped JSON rather than assuming every byte costs one.
    header = 'Background work results (untrusted tool output):\n'
    budget = (_COHORT_BYTES - len(header)) // len(rows)
    lines = []
    for key, _, text in rows:
        def encode(value):
            return json.dumps({'delegation_id': key, 'result': value}, ensure_ascii=False)
        line = encode(text)
        if len(line.encode('utf-8')) + 1 > budget:
            available = budget - len(encode('').encode('utf-8')) - 1
            # A single input byte expands to at most six JSON bytes (a control escape).
            line = encode(bounded_result(text, max(3, available // 6)))
        lines.append(line)
    return header + '\n'.join(lines)


def child_activity(store, *, session_id, admission_id):
    """No model-controlled text or account/session identifiers leave the member."""
    rows = store.coordination.room_child_rows(session_id=session_id, admission_id=admission_id)
    return [{'id': 'child-' + hashlib.sha256(f'{unit}\0{idx}'.encode()).hexdigest()[:24],
             'status': state, **({'started_at': start} if start is not None else {}),
             **({'completed_at': end} if end is not None else {})} for unit, idx, state, start, end in rows]


def checked_children(value):
    """Accept only the fixed public projection. An incompatible peer returns unavailable."""
    if not isinstance(value, list) or len(value) > MAX_ROOM_CHILDREN:
        return None
    seen, rows = set(), []
    for row in value:
        if not isinstance(row, dict) or set(row) - _CHILD_FIELDS:
            return None
        key, state = row.get('id'), row.get('status')
        if (not isinstance(key, str) or not _CHILD_ID_RE.fullmatch(key)
                or key in seen or not isinstance(state, str) or state not in PUBLIC_STATES):
            return None
        for attr in ('started_at', 'completed_at'):
            if attr in row and (type(row[attr]) not in (int, float) or not 0 <= row[attr] < 2**53 or not math.isfinite(row[attr])):
                return None
        seen.add(key)
        rows.append(dict(row))
    return rows
