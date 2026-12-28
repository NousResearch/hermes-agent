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


def _status(live, handle, pending) -> str:
    if handle.execution_state == 'running':
        from gateway.session_server_requests import open_requests
        sid = handle.ref.session_id
        # A question holds the turn: a shared control (approval) or a viewer request (clarify batch,
        # sudo, secret, vault) still open on the stream. Read-only: a poll must not prune (``snapshot``
        # with this listing's generation would settle a successor turn's prompts, and it is the viewer's).
        asked = live.controls.waiting_kinds() or open_requests(live.event_stream, sid)
        return 'waiting' if asked else 'working'
    # Admitted, not yet claimed by the drain: the turn exists, its agent has not started.
    return 'starting' if any(row['status'] == 'queued' for row in pending) else 'idle'


def _statuses(entries) -> list[str]:
    """Worker thread: a running turn's status takes its stream lock and the approval and viewer-request
    locks, which the turn's own thread holds while it asks."""
    return [_status(entry.live, entry.handle, entry.pending) for entry in entries]


def _visible_to_viewer(connection, entry, internal_sources):
    if entry.closed:
        return False
    source = entry.row.get('source')
    if source not in internal_sources:
        return True
    # Desktop can resume a CLI one-shot. Its 45 s watchdog treats absence as
    # completion. Only that attached viewer needs liveness; keep the run out
    # of the picker and other connections' snapshots.
    if source != 'oneshot':
        return False
    subscription = connection.subscriptions.get(entry.session_id)
    return subscription is not None and entry.live.subscribers.get(subscription) == connection.actor


async def active_list(connection, ref, params):
    if set(params) - {'profile', 'current_session_id'}:
        raise AuthorityRefusal('invalid_params')
    if 'session:read' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    from gateway.session_live_listing import live_entries, running_turn_started_at
    from persistence.conversation.sessions import INTERNAL_LISTING_SOURCES
    authority = connection.authority
    current = str(params.get('current_session_id') or '')
    entries = [entry for entry in await live_entries(authority, connection.actor)
               if _visible_to_viewer(connection, entry, INTERNAL_LISTING_SOURCES)]
    if not entries:
        return {'sessions': []}
    statuses = await asyncio.to_thread(_statuses, entries)
    if authority.retiring or authority.retired:
        return {'sessions': []}  # parked or unserved during the read, as ``live_entries`` answers
    rows = []
    for entry, status in zip(entries, statuses):
        if authority.sessions.get(entry.session_id) is not entry.live:
            continue  # retired or restored anew during the read, as ``live_entries`` drops one
        row = entry.row
        # The viewer can detach while turn statuses are read off the event loop.
        if row.get('source') == 'oneshot' and (
            status == 'idle' or not _visible_to_viewer(connection, entry, INTERNAL_LISTING_SOURCES)
        ):
            continue
        sid, started = entry.session_id, float(row.get('started_at') or 0)
        rows.append({'current': sid == current, 'id': sid, 'session_key': sid,
                     'last_active': float(row.get('ended_at') or started), 'started_at': started,
                     'message_count': int(row.get('message_count') or 0),
                     'model': str(row.get('model') or ''), 'preview': '', 'title': row.get('title') or '',
                     'source': row.get('source'), 'status': status,
                     'turn_started_at': running_turn_started_at(entry.pending)})
    return {'sessions': rows}
