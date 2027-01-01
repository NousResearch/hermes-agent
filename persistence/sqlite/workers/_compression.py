"""Closed compression operations on the worker receipt's connection, and the receipt-aware assignment reads the owner
makes before a worker request.

No handler opens a connection or commits. The read handlers run the conversation family's read bodies over
:class:`_ReceiptView`, which answers their reads on the receipt's connection, and the write handlers run the owner's
own transaction bodies, so the two cannot drift. ``compression.lock.release`` has no producer and no handler.
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from contextlib import AbstractContextManager, nullcontext
from functools import partial

from persistence.authority.vocabulary import admission_fingerprint
from persistence.core.errors import AuthorityRefusal, CooldownRestoreRefused
from persistence.sqlite._schema_ddl import _sql_json_extract
from persistence.workers.vocabulary import HANDOFF_MESSAGE_FIELDS, SIDECAR_KEYS, row_annotations

from ..authority._runtime import _text, _worker_assignment
from ..conversation._store import compression as chains, messages as transcripts, sessions
from ..conversation._store.core import _CONVERSATION_ROW_COLUMNS
from ..conversation._store.messages_sql import _lineage_rows_sql
from ._context import worker_context


# --- closed payload checks ------------------------------------------------------------------------


def _require(valid, refusal='invalid_params'):
    if not valid:
        raise AuthorityRefusal(refusal)


def _fields(payload, required, optional=()):
    _require(isinstance(payload, dict) and set(required) <= set(payload) <= {*required, *optional})


def _number(value):
    _require(type(value) in (int, float) and math.isfinite(value))
    return value


def _ttl(value):
    _require(0.1 <= _number(value) <= 3600)
    return value


def _optional(value, check):
    """``value``, which is None or passes ``check``."""
    _require(value is None or check(value))
    return value


def _is_str(value):
    return isinstance(value, str)


def _is_count(value):
    return type(value) is int and value >= 0


def _is_row_id(value):
    return type(value) is int and 1 <= value <= 0x7FFFFFFFFFFFFFFF


def _is_list_of(check, value):
    return isinstance(value, list) and all(map(check, value))


_is_dict_list = partial(_is_list_of, lambda item: isinstance(item, dict))
_is_uid_list = partial(_is_list_of, lambda item: isinstance(item, str) and bool(item))


def _handoff_messages(conn, sid, messages):
    _require(isinstance(messages, list))
    for msg in messages:
        _require(isinstance(msg, dict) and set(msg) <= HANDOFF_MESSAGE_FIELDS
                 and msg.get('role') in ('user', 'assistant', 'system', 'tool'))
        _require('_row_id' not in msg or conn.execute('SELECT 1 FROM messages WHERE session_id=? AND id=?',
                                                      (sid, msg['_row_id'])).fetchone(), 'permission_denied')


# --- lease, cooldown and counters -----------------------------------------------------------------


def worker_compression_lock(holder, conn, sid, payload, *, action):
    if action == 'holder':
        _fields(payload, ())
        row = conn.execute('SELECT holder FROM compression_locks WHERE session_id=? AND expires_at>?',
                           (sid, time.time())).fetchone()
        return {'value': row[0] if row else None}
    _fields(payload, ('holder',), ('ttl_seconds',))
    lease_holder = _text(payload['holder'])
    now = time.time()
    expires_at = now + _ttl(payload.get('ttl_seconds', 300.0))
    if action == 'renew':
        return {'value': conn.execute('UPDATE compression_locks SET expires_at=? WHERE session_id=? AND holder=?',
                                      (expires_at, sid, lease_holder)).rowcount > 0}
    from ..authority.coordination import _claim_lease_row
    from process_identity import holder_process_is_dead
    acquired, _reclaimed = _claim_lease_row(conn, 'compression_locks', 'session_id', sid, lease_holder, now, expires_at,
                                            lambda h, e: e < now or holder_process_is_dead(h))
    return {'value': acquired}


def worker_cooldown_record(holder, conn, sid, payload):
    _fields(payload, ('cooldown_until', 'error'))
    deadline = _number(payload['cooldown_until'])
    conn.execute(chains._RECORD_COOLDOWN_SQL, (deadline, deadline, _optional(payload['error'], _is_str), sid))
    return {'value': None}


def worker_cooldown_restore(holder, conn, sid, payload):
    _fields(payload, ('snapshot',))
    snapshot = payload['snapshot']
    _fields(snapshot, ('session_exists', 'cooldown_until', 'error'))
    _require(type(snapshot['session_exists']) is bool)
    if not snapshot['session_exists']:
        raise CooldownRestoreRefused(sid, 'cannot restore absent compression cooldown row: session now exists')
    deadline, error = snapshot['cooldown_until'], _optional(snapshot['error'], _is_str)
    if deadline is not None:
        _number(deadline)
    conn.execute(chains._SET_COOLDOWN_SQL, (deadline, error, sid))
    actual = conn.execute(chains._COOLDOWN_ROW_SQL, (sid,)).fetchone()
    if actual is None or tuple(actual) != (deadline, error):
        raise CooldownRestoreRefused(sid, 'compression cooldown rollback verification failed')
    return {'value': None}


def worker_cooldown_clear(holder, conn, sid, payload):
    _fields(payload, ())
    return worker_cooldown_restore(holder, conn, sid, {'snapshot': {
        'session_exists': True, 'cooldown_until': None, 'error': None}})


def worker_compression_counter(holder, conn, sid, payload, *, column):
    _fields(payload, ('value',))
    value = payload['value']
    if column != 'compression_recovery_deadline':
        _require(_is_count(value))
    elif value is not None:
        _number(value)
    conn.execute(f'UPDATE sessions SET {column}=? WHERE id=?', (value, sid))
    return {'value': None}


# --- lineage reads --------------------------------------------------------------------------------


class _ReceiptView:
    """Reuse production read algorithms on the receipt connection, never a second handle.

    The conversation family's read bodies take a store holder; this view stands in for it. Only read primitives
    are provided; it cannot start or commit a write, and it never drains the accounting queue.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def _read_ctx(self, *, reopen: bool = True, pooled_only: bool = False) -> AbstractContextManager[sqlite3.Connection]:
        return nullcontext(self.conn)

    def _read_one(self, sql, params=()):
        return self.conn.execute(sql, params).fetchone()

    def _read_all(self, sql, params=()):
        return self.conn.execute(sql, params).fetchall()

    def flush_token_counts(self):
        return True

    def flush_for_read(self):
        return True


def _authorize(view, assigned, target):
    """The ids the worker may read: attribution ancestry, never unrelated siblings or foreign trees."""
    _text(target)
    readable = sessions._session_lineage_root_to_tip(view, assigned) + chains.get_compression_chain(view, assigned)
    _require(target in readable, 'permission_denied')
    return readable


def worker_lineage_context(holder, conn, sid, payload):
    _fields(payload, ('target',))
    _authorize(_ReceiptView(conn), sid, payload['target'])
    return worker_context(holder, conn, payload['target'], {})


def worker_lineage(holder, conn, sid, payload):
    _fields(payload, ('target',))
    view, target = _ReceiptView(conn), payload['target']
    return {'readable_ids': _authorize(view, sid, target),
            'lineage': chains.get_compression_lineage(view, target),
            'root': transcripts.get_conversation_root(view, target),
            'tip': chains.get_compression_tip(view, target),
            'resume': transcripts.resolve_resume_session_id(view, target),
            'identity': sessions.declared_scope_identity(view, target),
            'tool_root': chains.get_tool_rotation_root(view, target)}


def worker_boundary(holder, conn, sid, payload):
    _fields(payload, ('session_key', 'source'))
    row = worker_context(holder, conn, sid, {})['session']
    _require((row['session_key'], row['source']) == (payload['session_key'], payload['source']), 'permission_denied')
    return {'value': transcripts.latest_conversation_boundary(
        _ReceiptView(conn), payload['session_key'], payload['source'])}


def worker_history(holder, conn, sid, payload):
    _fields(payload, ('target', 'include_ancestors', 'include_inactive', 'repair_alternation',
                      'include_row_ids', 'include_compacted'))
    _require(all(type(v) is bool for k, v in payload.items() if k != 'target'))
    view, target = _ReceiptView(conn), payload['target']
    _authorize(view, sid, target)
    ids = transcripts._resume_lineage_ids(view, target) if payload['include_ancestors'] else [target]
    active = transcripts._active_clause(payload['include_inactive'], payload['include_compacted'])
    display = payload['include_compacted'] and not payload['include_inactive']
    columns = f'session_id, compacted, display_order, {_CONVERSATION_ROW_COLUMNS}' if display else _CONVERSATION_ROW_COLUMNS
    rows = conn.execute(_lineage_rows_sql(columns, ids, active), ids).fetchall()
    if display:  # the owner's display reads' rule: a message whose newest copy was removed stays hidden
        rows = transcripts._with_removed_identities(view, rows, ids)
    if payload['include_compacted']:
        rows = transcripts._dedupe_display_generations(holder, rows, drop_removed=display)
    options = {key: payload[key] for key in ('include_ancestors', 'repair_alternation', 'include_row_ids')}
    return {'messages': transcripts._rows_to_conversation(holder, rows, session_id=target, **options)}


def worker_watermark(holder, conn, sid, payload):
    _fields(payload, ())
    return {'value': conn.execute('SELECT COALESCE(MAX(id),0) FROM messages WHERE session_id=? AND active=1',
                                  (sid,)).fetchone()[0]}


# --- archive and publish --------------------------------------------------------------------------


def archive_on_connection(holder, conn, session_id, compacted_messages, **commit):
    """The owner's in-place compaction body on this receipt's connection."""
    return transcripts._archive_and_compact_on_conn(holder, conn, session_id, compacted_messages, **commit)


def publish_on_connection(holder, conn, **publication):
    """The owner's rotation body (:class:`ChildPublication` fields) on this receipt's connection. A worker's agent
    skips its own goal/loop/heartbeat carry (agent/compaction/turn/runtime_bridge.py): the rotation moves it."""
    child = chains.ChildPublication(**publication)
    chains._publish_compression_child_on_conn(holder, conn, child)
    _migrate_rotation_automation(holder, conn, child.parent_session_id, child.child_session_id)


def worker_archive(holder, conn, sid, payload):
    _fields(payload, ('messages', 'model_config_patch', 'watermark', 'lock_holder', 'tail_count'),
            optional=('carried_messages', 'covered_ids', 'unresolved_held', 'held_for_cas', 'system_prompt'))
    commit = {**payload, 'carried_messages': payload.get('carried_messages') or []}
    messages = commit.pop('messages')
    _optional(payload.get('system_prompt'), _is_str)
    _handoff_messages(conn, sid, messages)
    # ``held_for_cas`` is the lease-less CAS fence (#124102): dicts projected to the closed handoff fields plus
    # the persistence marker the owner's compare reads.
    for key in ('carried_messages', 'unresolved_held', 'held_for_cas'):
        _optional(commit.get(key), _is_dict_list)
    _optional(payload.get('covered_ids'), partial(_is_list_of, lambda i: type(i) is int and i > 0))
    _optional(payload['watermark'], _is_count)
    _optional(payload['lock_holder'], _text)  # None: a proactive prune archives without a lease, like the owner path
    _optional(payload['model_config_patch'], lambda patch: isinstance(patch, dict) and set(patch) <= SIDECAR_KEYS)
    _require(_is_count(payload['tail_count']))
    value = archive_on_connection(holder, conn, sid, messages, **commit)
    return {'value': value, 'annotations': row_annotations(messages)}


def _automation_status(raw):
    # Unreadable is neither movable nor cleared. Leave the original bytes in place
    # without blocking publication or overwriting an unreadable destination.
    try:
        data = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        data = None
    if not isinstance(data, dict):
        return None, None
    return data, data.get('status') or 'active'  # the state models' own default


def _migrate_rotation_automation(holder, conn, parent, child):
    """Move the parent's goal/heartbeat/loop rows to the child byte for byte and archive the parent's as
    ``cleared``. The stored payload is the command-side model's (blocker sequence, evidence, criteria, a
    loop's tick claim, fields a newer release adds), so it is never re-encoded through a narrower model;
    an in-flight claimed write recognises its row on the child by that identical payload."""
    for family in ('goal', 'heartbeat', 'loop'):
        old_key, new_key = f'{family}:{parent}', f'{family}:{child}'
        stored = dict(conn.execute('SELECT key, value FROM state_meta WHERE key IN (?, ?)', (old_key, new_key)).fetchall())
        data, status = _automation_status(stored.get(old_key))
        if data is None or status == 'cleared':
            continue
        if new_key in stored and (family != 'heartbeat' or _automation_status(stored[new_key])[1] != 'cleared'):
            continue
        holder.set_meta(new_key, stored[old_key], cursor=conn)
        holder.set_meta(old_key, json.dumps(dict(data, status='cleared')), cursor=conn)


def _checked_publication(holder, conn, sid, payload):
    """The :class:`ChildPublication` fields of a worker's publish payload."""
    _fields(payload, ('child_session_id', 'source', 'messages', 'model', 'model_config', 'system_prompt',
                      'cwd', 'profile_name', 'compression_lock_holder', 'require_compression_lease',
                      'require_lease_refresh', 'lease_ttl_seconds', 'watermark', 'watermark_ceiling'),
            optional=('excluded_tail_ids', 'excluded_tail_uids'))
    child = _text(payload['child_session_id'])
    _text(payload['compression_lock_holder'])
    _optional(payload['watermark'], _is_count)
    _optional(payload['watermark_ceiling'], _is_count)
    _optional(payload.get('excluded_tail_ids'), partial(_is_list_of, _is_row_id))
    _optional(payload.get('excluded_tail_uids'), _is_uid_list)
    _require(payload['require_compression_lease'] is True and type(payload['require_lease_refresh']) is bool)
    _ttl(payload['lease_ttl_seconds'])
    _handoff_messages(conn, sid, payload['messages'])
    parent = worker_context(holder, conn, sid, {})['session']
    _require(all(payload[key] in (None, parent[key]) for key in ('source', 'cwd', 'profile_name')), 'permission_denied')
    _optional(payload['model'], _is_str)
    _optional(payload['system_prompt'], _is_str)
    _optional(payload['model_config'], lambda config: isinstance(config, dict))
    config, prior = dict(payload['model_config'] or {}), sessions._parse_model_config(parent['model_config'])
    markers = ('_branched_from', '_delegate_from', '_reset_from')
    _require(all(config[key] == prior.get(key) for key in markers if key in config), 'permission_denied')
    config.update((key, prior[key]) for key in markers if key in prior)
    _require(conn.execute('SELECT 1 FROM sessions WHERE id=?', (child,)).fetchone() is None, 'permission_denied')
    return {**payload, 'parent_session_id': sid, 'model_config': config}


def worker_publish(holder, conn, sid, payload):
    publication = _checked_publication(holder, conn, sid, payload)
    child = publication['child_session_id']
    worker = conn.execute("SELECT * FROM worker_executions WHERE session_id=? AND status IN ('registered','running')", (sid,)).fetchone()
    _require(worker is not None, 'stale_generation')
    publish_on_connection(holder, conn, **publication)
    conn.execute('UPDATE sessions SET runtime_generation=? WHERE id=?', (worker['generation'], child))
    conn.execute('UPDATE worker_executions SET session_id=? WHERE execution_id=?', (child, worker['execution_id']))
    # The FIFO/retry key is immutable; only physical lineage follows rotation.
    conn.execute("UPDATE session_admissions SET lineage_json=json_insert(lineage_json,'$[#]',?) "
                 "WHERE json_extract(lineage_json,'$[#-1]')=? AND generation=? AND owner_epoch=? "
                 "AND status IN ('started','unknown') AND status!='terminal'",  # as the open-rows index states it
                 (child, sid, worker['generation'], worker['owner_epoch']))
    return {'value': None, 'worker_assignment': {'parent': sid, 'session_id': child},
            'annotations': row_annotations(payload['messages'])}


# --- receipt-aware assignment ---------------------------------------------------------------------


def worker_receipt_assignment(conn, execution_id, session_id, generation, sequence, digest):
    """Only an identical already-committed publication can retry its old assignment."""
    receipt = conn.execute('SELECT payload_digest,result_json FROM worker_receipts WHERE execution_id=? AND sequence=?',
                           (execution_id, sequence)).fetchone()
    if receipt and receipt['payload_digest'] == digest:
        assignment = json.loads(receipt['result_json']).get('worker_assignment')
        if assignment and assignment['parent'] == session_id:
            session_id = conn.execute('SELECT session_id FROM worker_executions WHERE execution_id=?',
                                      (execution_id,)).fetchone()['session_id']
    return _worker_assignment(conn, execution_id, session_id, generation)


def worker_claim_origin(holder, params):
    """Keep the producer claim bound to its original identity after physical rotation."""
    with holder._read_ctx() as conn:
        row = conn.execute("SELECT result_json FROM worker_receipts WHERE execution_id=? "
                           f"AND {_sql_json_extract('result_json', '$.worker_assignment.parent')} IS NOT NULL "
                           "ORDER BY sequence LIMIT 1",
                           (params['execution_id'],)).fetchone()
    return json.loads(row[0])['worker_assignment']['parent'] if row else params['session_id']


def worker_retry_target(holder, params):
    """Transport verification accepts old targets only for exact publication replay."""
    if params.get('operation') != 'compression.publish':
        return params['session_id']
    digest = admission_fingerprint(canonical_target=params['session_id'],
        payload={'operation': params['operation'], 'payload': params['payload']})
    with holder._read_ctx() as conn:
        row = worker_receipt_assignment(conn, params['execution_id'], params['session_id'],
                                        params['generation'], params['sequence'], digest)
    return row['session_id']


# --- recovery and cleanup -------------------------------------------------------------------------


def worker_reopen(holder, conn, sid, payload):
    _fields(payload, ())
    return {'value': chains._reopen_orphan_on_conn(conn, sid)}


def _cleanup_target(holder, conn, sid, payload):
    """``(target, lease holder, turn-lease key)`` for a cleanup inside the worker's own conversation."""
    _fields(payload, ('target', 'holder'))
    target, lease_holder = _text(payload['target']), _text(payload['holder'])
    _authorize(_ReceiptView(conn), sid, target)
    key = chains._session_turn_lease_key_on_conn(holder, conn, sid)
    _require(key == chains._session_turn_lease_key_on_conn(holder, conn, target), 'permission_denied')
    return target, lease_holder, key


def worker_compression_cleanup(holder, conn, sid, payload):
    target, lease_holder, _key = _cleanup_target(holder, conn, sid, payload)
    conn.execute('DELETE FROM compression_locks WHERE session_id=? AND holder=?', (target, lease_holder))
    return {'value': None}


def worker_turn_cleanup(holder, conn, sid, payload):
    _target, lease_holder, key = _cleanup_target(holder, conn, sid, payload)
    conn.execute('DELETE FROM session_turn_leases WHERE conversation_id=? AND holder=?', (key, lease_holder))
    return {'released': True}


def worker_compression_append(holder, conn, sid, payload):
    _fields(payload, ('messages', 'compression_lock_holder', 'turn_lease_holder', 'turn_lease_ttl_seconds'))
    _handoff_messages(conn, sid, payload['messages'])
    _optional(payload['compression_lock_holder'], _text)
    _optional(payload['turn_lease_holder'], _text)
    _ttl(payload['turn_lease_ttl_seconds'])
    count = transcripts._append_messages_in_transaction(holder, conn, sid, **payload)
    return {'count': count, 'annotations': row_annotations(payload['messages'])}


WORKER_COMPRESSION_HANDLERS = {
    'turn.cleanup': worker_turn_cleanup,
    'compression.append': worker_compression_append,
    'compression.reopen': worker_reopen,
    'compression.cleanup': worker_compression_cleanup,
    'compression.watermark': worker_watermark,
    'compression.archive': worker_archive,
    'compression.publish': worker_publish,
    'compression.context': worker_lineage_context,
    'compression.lineage': worker_lineage,
    'compression.boundary': worker_boundary,
    'compression.history': worker_history,
    **{'compression.lock.' + action: partial(worker_compression_lock, action=action)
       for action in ('acquire', 'renew', 'holder')},
    'compression.cooldown.record': worker_cooldown_record,
    'compression.cooldown.restore': worker_cooldown_restore,
    'compression.cooldown.clear': worker_cooldown_clear,
    **{'compression.' + name: partial(worker_compression_counter, column=column)
       for name, column in (('fallback', 'compression_fallback_streak'),
                            ('ineffective', 'compression_ineffective_count'),
                            ('count', 'compression_count'),
                            ('recovery', 'compression_recovery_deadline'))},
}
