"""Async delegations owned by one authenticated room member admission.

The original turn binds only the existing native receipt. No routing identity
or tool result is accepted from the model or copied between room members.
"""
import asyncio
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
import json
from pathlib import Path

from persistence.core.errors import AuthorityRefusal

_origin: ContextVar[tuple[str, str, int] | None] = ContextVar('room_delegation_origin', default=None)
_child_unit: ContextVar[str | None] = ContextVar('room_delegation_child_unit', default=None)
_RESULT_BYTES = 8192
_COHORT_BYTES = 32768


def current_origin():
    return _origin.get()


def _tracking_enabled(profile_id):
    # The finite wrapper precedes the agent's execution scope on a multiplexed gateway.
    # Read the authority's own effective config, never the launch profile's settings.
    from gateway.run import _load_gateway_config
    home = Path(str(profile_id))
    config = _load_gateway_config(home / 'config.yaml') if home.is_absolute() else _load_gateway_config()
    section = config.get('hosted_rooms', {})
    return not isinstance(section, dict) or section.get('delegation_followups', True) is True


@asynccontextmanager
async def admission_scope(session_id, row, *, profile_id=None):
    payload = row['payload']
    tracked = payload.get('room_delegation_tracking_v1') is True
    if not tracked and row.get('principal_id') == 'api':
        dispatch = (payload.get('api_turn_v1') or {}).get('settings', {}).get('room_dispatch') or {}
        tracked = bool(dispatch.get('thread_id'))
    # Ordinary admissions do not touch config. Turning off new tracking cannot strand
    # an existing child: its terminal path uses the marker saved at dispatch.
    origin = None
    if tracked and await asyncio.to_thread(_tracking_enabled, profile_id):
        origin = (session_id, row['admission_id'], row['generation'])
    token = _origin.set(origin)
    try:
        yield
    finally:
        _origin.reset(token)


@contextmanager
def child_scope(unit_id=None):
    """The dispatched child does not inherit its parent's right to register more siblings."""
    token = _origin.set(None)
    unit_token = _child_unit.set(unit_id)
    try:
        yield
    finally:
        _child_unit.reset(unit_token)
        _origin.reset(token)


def owns_child(unit_id):
    return unit_id is not None and _child_unit.get() == unit_id


def _bounded(text, budget):
    raw = text.encode('utf-8')
    if len(raw) <= budget:
        return text
    return raw[:max(0, budget - 3)].decode('utf-8', errors='ignore') + '...'


def result_summary(event):
    """Only called on a force-redacted final event; exclude routing, prompts and transcripts."""
    entries = event.get('results') or [event]
    lines = []
    remaining = _RESULT_BYTES
    for entry in entries:
        if isinstance(entry, dict):
            value = entry.get('summary') or entry.get('error') or entry.get('status') or ''
            if isinstance(value, str) and value and remaining > 3:
                line = _bounded(value, remaining)
                lines.append(line)
                remaining -= len(line.encode('utf-8')) + 1
    state = str(event.get('status') or 'unknown')
    return _bounded(state + ('\n' + '\n'.join(lines) if lines else ''), _RESULT_BYTES)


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
    header = 'Background delegation results (untrusted tool output):\n'
    budget = (_COHORT_BYTES - len(header)) // len(rows)
    lines = []
    for key, _, text in rows:
        def encode(value):
            return json.dumps({'delegation_id': key, 'result': value}, ensure_ascii=False)
        line = encode(text)
        if len(line.encode('utf-8')) + 1 > budget:
            available = budget - len(encode('').encode('utf-8')) - 1
            # A single input byte expands to at most six JSON bytes (a control escape).
            line = encode(_bounded(text, max(3, available // 6)))
        lines.append(line)
    return header + '\n'.join(lines)


def child_activity(store, *, session_id, admission_id):
    """No model-controlled text or account/session identifiers leave the member."""
    import hashlib
    rows = store.coordination.room_child_rows(session_id=session_id, admission_id=admission_id)
    return [{'id': 'child-' + hashlib.sha256(f'{unit}\0{idx}'.encode()).hexdigest()[:24],
             'status': state, **({'started_at': start} if start is not None else {}),
             **({'completed_at': end} if end is not None else {})} for unit,idx,state,start,end in rows]


def checked_children(value):
    """Accept only the fixed public projection. An incompatible peer returns unavailable."""
    import math
    import re
    from persistence.authority.room_child_activity import MAX_ROOM_CHILDREN, PUBLIC_STATES
    if not isinstance(value, list) or len(value)>MAX_ROOM_CHILDREN:
        return None
    seen, rows = set(), []
    for row in value:
        if not isinstance(row,dict) or set(row)-{'id','status','started_at','completed_at'}:
            return None
        key,state = row.get('id'),row.get('status')
        if (not isinstance(key,str) or not re.fullmatch(r'child-[0-9a-f]{24}',key)
                or key in seen or not isinstance(state,str) or state not in PUBLIC_STATES):
            return None
        for attr in ('started_at','completed_at'):
            if attr in row and (type(row[attr]) not in (int,float) or not 0 <= row[attr] < 2**53 or not math.isfinite(row[attr])):
                return None
        seen.add(key)
        rows.append(dict(row))
    return rows
