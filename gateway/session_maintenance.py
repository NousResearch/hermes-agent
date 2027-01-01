"""Maintenance view of the turns a live session is holding.

The Sessions page shows the durable queue of every active session: how many
messages are queued and which admissions are fenced ``unknown`` (a turn lost
across an owner restart). An ``unknown`` head blocks every later send, so the
page offers the same fenced acknowledgement the CLI's ``hermes sessions
discard`` uses (``SessionAuthority.resolve_unknown``): the lost input is NOT
replayed and the queued followers run in order afterwards.
"""
from __future__ import annotations

import asyncio

from gateway.session_contract import SessionActor, SessionRef
from gateway.session_persistence import authority_persistence
from persistence.core.errors import AuthorityRefusal

# The dashboard is an authenticated operator surface: it may acknowledge a
# lost turn of any session it serves, as the CLI discard does.
_WEB_CAPABILITIES = frozenset({'session:read', 'session:submit', 'session:control', 'session:operator'})
_WEB_ACTOR = 'web-dashboard'
_TEXT_LIMIT = 120


def _one_line(text, limit: int = _TEXT_LIMIT) -> str:
    line = ' '.join(str(text or '').split())
    return line if len(line) <= limit else line[: limit - 1] + '…'


def _pending_text(payload) -> str:
    """The public input text of a pending row (never its routing provenance)."""
    text = payload.get('text')
    if text is None:
        text = (payload.get('native_text_v1') or {}).get('event', {}).get('text', '')
    return text


def _admission_entry(row) -> dict:
    return {
        'admission_id': row['admission_id'],
        'short_id': row['admission_id'][:8],
        'seq': row['seq'],
        'text': _one_line(_pending_text(row['payload'])),
        'execution_generation': row['generation'],
    }


def maintenance_snapshot(authority) -> dict:
    """``{"sessions": [...]}`` for every active session holding a queued or stuck turn.

    Worker thread: reads the admission ledger (and each session's picker row)
    synchronously. Sessions with nothing waiting are omitted.
    """
    from gateway.session_queued_controls import pending_rows
    store = authority_persistence(authority)
    sessions = []
    for session_id in list(authority.sessions):
        ref = SessionRef(authority.profile_id, session_id)
        rows = pending_rows(authority, ref)
        queued = [row for row in rows if row['status'] == 'queued']
        stuck = [row for row in rows if row['status'] == 'unknown']
        if not queued and not stuck:
            continue
        info = store.sessions.list_row(session_id)
        sessions.append({
            'session_id': session_id,
            'title': info.title if info is not None else None,
            'source': info.source if info is not None else None,
            'queued': len(queued),
            'stuck': len(stuck),
            'admissions': [_admission_entry(row) for row in stuck],
        })
    sessions.sort(key=lambda entry: (-entry['stuck'], -entry['queued'], entry['session_id']))
    return {'sessions': sessions}


async def discard_stuck_turn(authority, session_id: str, admission_id: str):
    """Acknowledge one ``unknown`` admission through the authority's fenced
    ``resolve_unknown`` -- the exact path ``hermes sessions discard`` uses.

    The generation comes from the durable row, never the client, so a stale
    page cannot acknowledge a different execution.
    """
    store = authority_persistence(authority)
    row = await asyncio.to_thread(store.admissions.get, admission_id=admission_id)
    if row is None or row.target_session_id != session_id:
        raise AuthorityRefusal('not_found')
    if row.status != 'unknown':
        raise AuthorityRefusal('stale_generation')
    actor = SessionActor(_WEB_ACTOR, authority.profile_id, _WEB_CAPABILITIES, _WEB_ACTOR)
    return await authority.resolve_unknown(
        actor, SessionRef(authority.profile_id, session_id), admission_id, row.generation)
