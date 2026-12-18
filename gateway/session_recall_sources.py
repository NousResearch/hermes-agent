"""Desktop's private "supplied sources" footer under a reply (``message.recall_source.open``).

A reply row's ``display_metadata.recall_sources`` lists what recall supplied to it (provider, label,
date and an opaque ``ref``; ``agent/message_metadata.py::RECALL_SOURCES``). Opening one row reads that
receipt from the STORED reply the caller may read (session + row id + index: the client never names a
ref or a provider), then asks the session's own memory manager, in the session's profile, to reopen it
through ``MemoryProvider.open_recall_source``, which checks access now. A deleted or no longer readable
record, a provider no longer active in that profile, or a session with no loaded agent answers
``unavailable``; never recalled text the provider did not hand back.
"""
import asyncio
import json
from pathlib import Path

from gateway.session_busy_controls import authorize
from persistence.core.errors import AuthorityRefusal

_FIELDS = frozenset({'session_id', 'profile', 'row_id', 'index'})


def _parse(params):
    row_id, index = params.get('row_id'), params.get('index')
    if set(params) - _FIELDS or type(row_id) is not int or type(index) is not int or index < 0 or row_id < 0:
        raise AuthorityRefusal('invalid_params')
    return row_id, index


def _receipt_item(store, target, row_id, index):
    """The ``index``-th supplied item on the caller's stored reply ``row_id``, or None."""
    from persistence.core.identity import MessageId, SessionId
    row = store.messages.read_display_message(SessionId(target), MessageId(row_id))
    wire = row.as_wire_row() if row is not None else None
    if not wire or wire.get('role') != 'assistant':
        return None
    metadata = wire.get('display_metadata')
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return None
    items = (metadata or {}).get('recall_sources', {}).get('items') if isinstance(metadata, dict) else None
    if not isinstance(items, list) or index >= len(items) or not isinstance(items[index], dict):
        return None
    return items[index]


def _reopen(agent, item):
    manager = getattr(agent, '_memory_manager', None) if agent is not None else None
    if manager is None:
        return None
    return manager.open_recall_source(str(item.get('provider') or ''), str(item.get('ref') or ''))


async def open_source(connection, ref, params):
    row_id, index = _parse(params)
    authority = connection.authority
    if not ref.session_id or ref.session_id not in authority.sessions:
        raise AuthorityRefusal('not_found')
    authorize(connection, ref, params, 'session:read')
    from gateway.session_ancillary import _in_profile_scope, physical_target
    from gateway.session_persistence import authority_persistence
    item = await asyncio.to_thread(
        _receipt_item, authority_persistence(authority), physical_target(authority, ref), row_id, index)
    if item is None:
        raise AuthorityRefusal('not_found')
    label = {'provider': str(item.get('provider') or ''), 'source': str(item.get('source') or ''),
             'recorded_at': item.get('recorded_at') if isinstance(item.get('recorded_at'), str) else None}
    try:
        agent = authority.agent(ref)  # the session's own agent, built in its profile; None when not loaded
    except KeyError:
        agent = None
    opened = await asyncio.to_thread(_in_profile_scope, Path(authority.profile_id), _reopen, agent, item)
    if opened is None:
        return {'state': 'unavailable', **label}
    return {'state': 'open', **label, 'text': opened.text.strip()}
