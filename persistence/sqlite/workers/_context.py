"""Closed constructor-context operations inside the worker receipt transaction.

Identity and lineage remain owner-reserved. ``worker_context`` is the session-row read the compression handlers share;
the ``session.context`` operation it served has no producer and no handler.
"""

import json

from persistence.core.errors import AuthorityRefusal
from persistence.sqlite._schema_ddl import _non_continuation_child_sql
from persistence.workers.vocabulary import SIDECAR_KEYS


def worker_context(holder, conn, session_id, payload):
    if payload:
        raise AuthorityRefusal('invalid_params')
    row = conn.execute(
        'SELECT s.*, COALESCE(sp.prompt, s.system_prompt) AS _system_prompt_resolved, '
        'COALESCE(tp.prompt, s.tool_names) AS _tool_names_resolved '
        'FROM sessions s LEFT JOIN system_prompts sp ON sp.hash=s.system_prompt_hash '
        'LEFT JOIN system_prompts tp ON tp.hash=s.tool_names WHERE s.id=?',
        (session_id,),
    ).fetchone()
    from ..conversation._store.core import _session_row_dict
    return {'session': _session_row_dict(row)}


def worker_prompt(holder, conn, session_id, payload):
    if set(payload) != {'system_prompt'} or not (
            payload['system_prompt'] is None or isinstance(payload['system_prompt'], str)):
        raise AuthorityRefusal('invalid_params')
    conn.execute('UPDATE sessions SET system_prompt_hash=?, system_prompt=NULL WHERE id=?',
                 (holder._store_system_prompt(conn, payload['system_prompt']), session_id))
    from ..conversation._store.core import _delete_unreferenced_system_prompts
    _delete_unreferenced_system_prompts(conn)
    return {'value': None}


def worker_sidecars(holder, conn, session_id, payload):
    if set(payload) != {'patch'} or not isinstance(payload['patch'], dict) or set(payload['patch']) - SIDECAR_KEYS:
        raise AuthorityRefusal('invalid_params')
    from ..conversation._store.sessions import _merge_model_config_json
    merged = _merge_model_config_json(holder, conn, session_id, payload['patch'], on_missing='raise')
    conn.execute('UPDATE sessions SET model_config=? WHERE id=?', (merged, session_id))
    return {'value': None}


def worker_tool_names(holder, conn, session_id, payload):
    """The tools[] pin, same contract as the session store's ``update_session_tool_names``: any JSON pin
    (``{"version", "tools"[, "delegation_backend"]}`` today; a legacy name list) content-addressed through ``system_prompts``,
    ``None`` clears. Bounded so a worker cannot write an unbounded blob into the shared table."""
    if set(payload) != {'tool_names'}:
        raise AuthorityRefusal('invalid_params')
    pin = payload['tool_names']
    if pin is not None:
        if not isinstance(pin, (list, dict)):
            raise AuthorityRefusal('invalid_params')
        if isinstance(pin, list) and not all(isinstance(n, str) and 0 < len(n) <= 256 for n in pin):
            raise AuthorityRefusal('invalid_params')
        # ``delegation_backend``: the backend the pinned delegate_task was built from (agent/delegation_backends.py).
        backend = pin.get('delegation_backend', '') if isinstance(pin, dict) else ''
        if isinstance(pin, dict) and (not {'version', 'tools'} <= set(pin) <= {'version', 'tools', 'delegation_backend'}
                                      or not isinstance(pin['version'], str) or not isinstance(pin['tools'], list)
                                      or not isinstance(backend, str) or len(backend) > 64):
            raise AuthorityRefusal('invalid_params')
    encoded = None if pin is None else json.dumps(pin)
    if encoded is not None and len(encoded) > 4 * 1024 * 1024:
        raise AuthorityRefusal('invalid_params')
    conn.execute('UPDATE sessions SET tool_names=? WHERE id=?',
                 (holder._store_system_prompt(conn, encoded), session_id))
    from ..conversation._store.core import _delete_unreferenced_system_prompts
    _delete_unreferenced_system_prompts(conn)
    return {'value': None}


def worker_tail_role(holder, conn, session_id, payload):
    """The message store's ``latest_conversation_role`` on the receipt connection (failed-turn boundary)."""
    if payload:
        raise AuthorityRefusal('invalid_params')
    row = conn.execute("SELECT role FROM messages WHERE session_id=? AND active=1 "
                       "AND role NOT IN ('session_meta','system') ORDER BY id DESC LIMIT 1", (session_id,)).fetchone()
    return {'value': row[0] if row else None}


def worker_meeting_tagged(holder, conn, session_id, payload):
    """``agent.meeting_recall.is_meeting`` for this worker's own session, over the owner's lineage and tags."""
    if payload:
        raise AuthorityRefusal('invalid_params')
    from ..conversation._store.meeting_tags import lineage_meeting_tagged
    return {'value': bool(lineage_meeting_tagged(conn, session_id))}


def worker_mark_meeting(holder, conn, session_id, payload, *, profile_key):
    """``tools.meeting_ingest.mark_session`` for this worker's own session: the owner writes the session-scoped tag
    (the worker names no meeting, workspace or profile; *profile_key* is the owner store's scope); an existing lineage
    tag is kept. Without the store's scope there is no profile to tag with: ``unsupported_operation``."""
    if payload:
        raise AuthorityRefusal('invalid_params')
    if not profile_key:
        raise AuthorityRefusal('unsupported_operation')
    from ..conversation._store.meeting_tags import mark_session_meeting
    return {'value': bool(mark_session_meeting(conn, session_id, profile_key))}


# ``(id, parent_session_id)`` of ``?`` and each compression ancestor it continues: the continuation edge every
# lineage walk shares (``_SEGMENT_OF_SQL``: the parent ended ``compression`` and no marker of the child names it).
_SEGMENTS_SQL = (
    "WITH RECURSIVE segment(id) AS (SELECT ? UNION SELECT p.id FROM segment JOIN sessions c ON c.id = segment.id "
    "JOIN sessions p ON p.id = c.parent_session_id WHERE p.end_reason = 'compression'\n"
    + _non_continuation_child_sql("c.", "p.id")
    + ") SELECT s.id, s.parent_session_id FROM segment JOIN sessions s ON s.id = segment.id")


def _segments(conn, session_id):
    return dict(conn.execute(_SEGMENTS_SQL, (session_id,)).fetchall())


def _delegated_by(conn, source, session_id):
    """Whether this worker's conversation delegated *source*: the first segment of *source*'s compression chain
    (a compressed child's current segment points at its previous one) is a child of *session_id* or of a
    compression segment *session_id* continues (the parent rotated while the child ran). A grandchild's first
    segment hangs off the child, a sibling continuation of this conversation has no parent outside it."""
    own, chain = _segments(conn, session_id), _segments(conn, source)
    if not chain or source in own:
        return False
    roots = [parent for parent in chain.values() if parent not in chain]
    return len(roots) == 1 and roots[0] in own


def worker_inherit_meeting(holder, conn, session_id, payload):
    """``agent.meeting_recall.inherit_meeting`` for this worker's own session: copy the meeting tags of a subagent
    it delegated (``_delegated_by``) before the worker receives its summary."""
    source = payload.get('source') if set(payload) == {'source'} else None
    if not isinstance(source, str) or not source or source == session_id:
        raise AuthorityRefusal('invalid_params')
    if not _delegated_by(conn, source, session_id):
        raise AuthorityRefusal('permission_denied')
    from ..conversation._store.meeting_tags import inherit_meeting_tags
    return {'value': bool(inherit_meeting_tags(conn, session_id, source))}


def worker_row_role(holder, conn, session_id, payload):
    """The message store's ``get_message_role``: the role of an active row of THIS transcript, else None."""
    if set(payload) != {'row_id'} or type(payload['row_id']) is not int:
        raise AuthorityRefusal('invalid_params')
    row = conn.execute('SELECT role FROM messages WHERE id=? AND session_id=? AND active=1',
                       (payload['row_id'], session_id)).fetchone()
    return {'value': row[0] if row else None}


def stamp_cache_generation(conn, session_id, clock):
    """A worker's prompt-cache event with the owner's durable context generation, stamped in the
    usage receipt that carries it. The worker cannot read that count without an extra RPC through
    its write journal (whose failure is sticky), and the worker holds the turn, so the count at
    commit is the count its request saw. A column this build cannot parse is stored as sent."""
    from ..conversation._store.usage import _ARCHIVED_ROWS_SQL
    try:
        event = json.loads(clock)
    except ValueError:
        return clock
    if not isinstance(event, dict):
        return clock
    event['generation'] = int(conn.execute(_ARCHIVED_ROWS_SQL, (session_id,)).fetchone()[0])
    return json.dumps(event, separators=(',', ':'))
