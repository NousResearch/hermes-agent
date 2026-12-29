"""``session.transcript`` with ``subagent_id``: a delegated child's stored transcript, for a viewer of its
parent session (ported from #140477's ``subagent.transcript``, now one read with the stored pager).

A child is a session of its own in the owning profile's store, written message by message while it runs,
but ``session.resume`` refuses it and ``subagent.list`` rows are live-registry projections. This read joins
the two under the parent's authority: a running child is the one the parent's roster names (the
``subagent.list`` rule, nested children included); a finished one is found by the ``subagent_id`` stamped
on its row (``agent/subagents/sessions.py``), and only when its ancestry reaches this conversation
through delegate-child or compression-continuation hops. Anything else is ``available: false``.
"""
import asyncio

from persistence.core.errors import AuthorityRefusal

from gateway.session_busy_controls import authorize
from gateway.session_persistence import authority_persistence


def unavailable(session_id, subagent_id, running):
    return {'session_id': session_id, 'rows': [], 'next_cursor': None, 'reset': True,
            'subagent_id': subagent_id, 'available': False, 'running': running, 'child_session_id': None}


async def subagent_transcript(connection, ref, params, binding, held, limit, inline_images):
    authority = connection.authority
    # Cold adoption belongs to session.resume, never a child poll.
    if ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:read')
    return await asyncio.to_thread(_read, authority, authority.sessions[ref.session_id], ref, binding, held,
                                   limit, inline_images)


def _child(authority, live, ref, subagent_id):
    """``(child session id or None, running)``. In a worker thread, like ``subagent.list``: the roster is read
    under the session's event lock, which every streamed token takes too."""
    from gateway.session_ancillary import (
        _compression_lineage, _owner_objects, _require_current_route, _while_live, locked_projection, physical_target)
    from agent.subagents.sessions import stored_child_session

    def read_roster():
        target = physical_target(authority, ref)
        stored = _compression_lineage(getattr(authority, 'persistence', None), target)

        def roster():
            _require_current_route(authority, ref, target=target)
            return _owner_objects(authority, ref, include_fallback_evicted=True, stored=stored)[1]

        return locked_projection(authority, live, ref, roster), target

    records, target = _while_live(authority, live, ref, read_roster)
    record = next((r for r in records if r.get('subagent_id') == subagent_id), None)
    child = getattr(record.get('agent'), 'session_id', None) if record else None
    if isinstance(child, str) and child:
        return child, True
    store = authority_persistence(authority)
    return stored_child_session(store, subagent_id, _compression_lineage(store, target)), record is not None


def _read(authority, live, ref, binding, held, limit, inline_images):
    from gateway.session_authorities import owner_scope
    from gateway.session_stored_reads import read_transcript

    subagent_id = binding[1]
    with owner_scope(authority):  # every store read goes through the owning authority's own store
        child, running = _child(authority, live, ref, subagent_id)
        if child is None:
            return unavailable(ref.session_id, subagent_id, running)
        store = authority_persistence(authority)
        page = read_transcript(store, child, store.lineage.delegated_child_lineage_ids(child), binding, held, limit,
                               profile_home=authority.profile_id, inline_images=inline_images)
    return {'session_id': ref.session_id, **page, 'subagent_id': subagent_id, 'available': True,
            'running': running, 'child_session_id': child}
