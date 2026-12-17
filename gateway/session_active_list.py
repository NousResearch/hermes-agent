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
import logging
from dataclasses import replace

from persistence.core.errors import AuthorityRefusal

_log = logging.getLogger(__name__)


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


async def _rows_for(authority, actor, current):
    from gateway.session_live_listing import live_entries
    from persistence.conversation.sessions import INTERNAL_LISTING_SOURCES
    # The same population as the live ``session.list`` feed, hidden chats included: a hidden chat open
    # in a pane still needs its turn's liveness.
    entries = [entry for entry in await live_entries(authority, actor)
               if entry.row.get('source') not in INTERNAL_LISTING_SOURCES and not entry.closed]
    if not entries:
        return []
    statuses = await asyncio.to_thread(_statuses, entries)
    if authority.retiring or authority.retired:
        return []  # parked or unserved during the read, as ``live_entries`` answers
    rows = []
    for entry, status in zip(entries, statuses):
        if authority.sessions.get(entry.session_id) is not entry.live:
            continue  # retired or restored anew during the read, as ``live_entries`` drops one
        row = entry.row
        sid, started = entry.session_id, float(row.get('started_at') or 0)
        rows.append({'current': sid == current, 'id': sid, 'session_key': sid,
                     'last_active': float(row.get('ended_at') or started), 'started_at': started,
                     'message_count': int(row.get('message_count') or 0),
                     'model': str(row.get('model') or ''), 'preview': '', 'title': row.get('title') or '',
                     'source': row.get('source'), 'status': status})
    return rows


async def _unbound_remote_rows(connection, current):
    """Live rows across every serving authority for an unbound remote socket's silence probe.

    Only the server-marked single-remote socket (``chat_ws``: authenticated, no ticket profile
    home, no ``?profile=`` binding, no browser ``native_dial``) reaches this path. The probe has
    no profile and no session id, so a turn in a sibling profile would otherwise read as ended.
    A retiring sibling is skipped, and one sibling's refusal/store failure never hides the rest;
    the socket's own authority's failure is NOT swallowed, so a locked store still surfaces as
    ``storage_unavailable`` (Desktop keeps its turn ``unknown`` instead of settling it).
    """
    from gateway.session_controls import _profile_label

    actor = connection.actor
    rows = await _rows_for(connection.authority, actor, current)
    seen = {row['id'] for row in rows}
    runner = getattr(connection.authority, 'runner', None)
    registry = getattr(runner, 'session_authorities', None)
    if registry is None:
        return rows
    for authority in registry.serving():
        if (authority is connection.authority
                or getattr(authority, 'retiring', False)
                or getattr(authority, 'retired', False)):
            continue
        profile_actor = replace(actor, profile_id=authority.profile_id)
        try:
            found = await _rows_for(authority, profile_actor, current)
        except AuthorityRefusal as exc:
            _log.debug('session.active_list skipped profile %s: %s',
                       _profile_label(authority.profile_id), exc.reason)
            continue
        except Exception:  # health: allow BLE001 -- one broken sibling must not silence the probe
            _log.warning('session.active_list could not read profile %s',
                         _profile_label(authority.profile_id), exc_info=True)
            continue
        for row in found:
            if row['id'] in seen:
                continue
            seen.add(row['id'])
            rows.append(row)
    return rows


async def active_list(connection, ref, params):
    if set(params) - {'profile', 'current_session_id'}:
        raise AuthorityRefusal('invalid_params')
    if 'session:read' not in connection.actor.capabilities:
        raise AuthorityRefusal('permission_denied')
    current = str(params.get('current_session_id') or '')
    if not params.get('profile') and getattr(connection, 'unbound_remote_socket', False):
        return {'sessions': await _unbound_remote_rows(connection, current)}
    return {'sessions': await _rows_for(connection.authority, connection.actor, current)}
