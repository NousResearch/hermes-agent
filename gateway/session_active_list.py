"""``session.active_list`` on the session authority: the live state of the turns it owns.

Desktop's silent-turn check (``session-states.ts`` ``onEventSilence``) and its sidebar poll read
this verb. Unregistered here, the WS fell back to the legacy sidecar's handler, which lists only
the sidecar's own ``_sessions`` and never an authority-owned session: a foreground tool quiet for
45 s read as a reaped turn, and Desktop painted "Hermes ended this turn without a reply" over a
turn that was still running. Rows keep ``server._session_live_item``'s shape; ``id`` and
``session_key`` are both the session id, as ``session.resume`` reports them.
"""
from __future__ import annotations

import asyncio

from persistence.core.errors import AuthorityRefusal


def _waiting(running):
    """Worker: the *running* entries whose shared control (approval, clarify) still waits on the user.
    ``waiting_kinds`` takes each stream lock, which a turn worker may hold, so never on the loop."""
    return {entry.session_id for entry in running
            if entry.live.controls.waiting_kinds(generation=entry.handle.execution_generation)}


def _status(entry, waiting) -> str:
    if entry.handle.execution_state == 'running':
        from gateway.session_server_requests import open_requests
        # A question holds the turn: a shared control (approval) or a viewer request (clarify batch,
        # sudo, secret, vault) still open on the stream.
        asked = entry.session_id in waiting or open_requests(entry.live.event_stream, entry.session_id)
        return 'waiting' if asked else 'working'
    # Admitted, not yet claimed by the drain: the turn exists, its agent has not started.
    return 'starting' if any(row['status'] == 'queued' for row in entry.pending) else 'idle'


async def active_list(connection, ref, params):
    if set(params) - {'profile', 'current_session_id'}:
        raise AuthorityRefusal('invalid_params')
    if 'session:read' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    from gateway.session_live_listing import live_entries
    from persistence.conversation.sessions import INTERNAL_LISTING_SOURCES
    current = str(params.get('current_session_id') or '')
    # The same population as the live ``session.list`` feed, hidden chats included: a hidden
    # chat open in a pane still needs its turn's liveness.
    entries = [entry for entry in await live_entries(connection.authority, connection.actor)
               if entry.row.get('source') not in INTERNAL_LISTING_SOURCES and not entry.closed]
    running = [entry for entry in entries if entry.handle.execution_state == 'running']
    waiting = await asyncio.to_thread(_waiting, running) if running else set()
    rows = []
    for entry in entries:
        row = entry.row
        sid, started = entry.session_id, float(row.get('started_at') or 0)
        status = _status(entry, waiting)
        rows.append({'current': sid == current, 'id': sid, 'session_key': sid,
                     'last_active': float(row.get('ended_at') or started), 'started_at': started,
                     'message_count': int(row.get('message_count') or 0),
                     'model': str(row.get('model') or ''), 'preview': '', 'title': row.get('title') or '',
                     'source': row.get('source'), 'status': status})
    return {'sessions': rows}
