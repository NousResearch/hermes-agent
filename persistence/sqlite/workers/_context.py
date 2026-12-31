"""Closed constructor-context operations inside the worker receipt transaction.

Identity and lineage remain owner-reserved. ``worker_context`` is the session-row read the compression handlers share;
the ``session.context`` operation it served has no producer and no handler.
"""

import json

from persistence.core.errors import AuthorityRefusal
from persistence.workers.vocabulary import SIDECAR_KEYS


def worker_context(holder, conn, session_id, payload):
    if payload:
        raise AuthorityRefusal('invalid_params', field='payload', detail='session.context takes no parameters')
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
    if set(payload) != {'system_prompt'}:
        raise AuthorityRefusal('invalid_params', field='payload', detail='session.prompt takes exactly system_prompt')
    if not (payload['system_prompt'] is None or isinstance(payload['system_prompt'], str)):
        raise AuthorityRefusal('invalid_params', field='system_prompt', detail='must be a string or null')
    from ..conversation._store.prompt_refs import point_session_at_stored_text
    point_session_at_stored_text(conn, session_id, 'system_prompt_hash',
                                  holder._store_system_prompt(conn, payload['system_prompt']))
    return {'value': None}


def worker_sidecars(holder, conn, session_id, payload):
    if set(payload) != {'patch'}:
        raise AuthorityRefusal('invalid_params', field='payload',
                               detail='session.sidecars takes exactly {"patch": {...}}')
    if not isinstance(payload['patch'], dict):
        raise AuthorityRefusal('invalid_params', field='patch', detail='must be an object')
    unknown = sorted(set(payload['patch']) - SIDECAR_KEYS)
    if unknown:
        # A newer worker key an older owner never registered (run 2014: _fallback_probe_at before merge
        # 45ffb3536f9) is exactly this refusal; naming the key is what lets the report say which sidecar
        # the running owner's vocabulary lacks instead of reporting a bare invalid_params.
        raise AuthorityRefusal('invalid_params', field=f'patch.{unknown[0]}',
                               detail='not a worker-writable sidecar key for this owner'
                                      + (f' (+{len(unknown) - 1} more: {", ".join(unknown[1:])})' if len(unknown) > 1 else ''))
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
        # ``memory_provider_tool_names``: pinned tool names owned by an active memory provider (agent/tool_snapshot.py).
        backend = pin.get('delegation_backend', '') if isinstance(pin, dict) else ''
        mem_names = pin.get('memory_provider_tool_names', []) if isinstance(pin, dict) else []
        if isinstance(pin, dict) and (
            not {'version', 'tools'} <= set(pin) <= {'version', 'tools', 'delegation_backend', 'memory_provider_tool_names'}
            or not isinstance(pin['version'], str) or not isinstance(pin['tools'], list)
            or not isinstance(backend, str) or len(backend) > 64
            or not isinstance(mem_names, list)
            or not all(isinstance(n, str) and 0 < len(n) <= 256 for n in mem_names)
        ):
            raise AuthorityRefusal('invalid_params')
    encoded = None if pin is None else json.dumps(pin)
    if encoded is not None and len(encoded) > 4 * 1024 * 1024:
        raise AuthorityRefusal('invalid_params')
    from ..conversation._store.prompt_refs import point_session_at_stored_text
    point_session_at_stored_text(conn, session_id, 'tool_names', holder._store_system_prompt(conn, encoded))
    return {'value': None}


def worker_tail_role(holder, conn, session_id, payload):
    """The message store's ``latest_conversation_role`` on the receipt connection (failed-turn boundary)."""
    if payload:
        raise AuthorityRefusal('invalid_params')
    row = conn.execute("SELECT role FROM messages WHERE session_id=? AND active=1 "
                       "AND role NOT IN ('session_meta','system') ORDER BY id DESC LIMIT 1", (session_id,)).fetchone()
    return {'value': row[0] if row else None}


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
