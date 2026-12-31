"""The worker receipt transaction and the runtime operations it runs.

:func:`apply_worker_receipt` is the one receipt transaction every receipted worker verb runs; :func:`mutate_worker_execution`
builds the handler table of the closed worker operations and runs it. The operations ``session.context``,
``turn.release`` and ``compression.lock.release`` have no producer and no handler, so the dispatcher refuses them as it
refuses any unknown operation. Handlers take the store holder and the transaction's connection, and never commit.
"""

import json
from typing import Any

from persistence.authority.vocabulary import admission_fingerprint
from persistence.core.errors import AuthorityRefusal
from persistence.workers.vocabulary import (
    RECEIPT_ANNOTATION_PAGE_BYTES, RECEIPT_PAYLOAD_MAX_BYTES, RECEIPT_RESULT_MAX_BYTES, WORKER_MESSAGE_FIELDS,
    row_annotations)

# A long receipt's per-row annotations are served in pages (``receipt.annotations``) instead of inline
# over the worker wire. The receipt itself always stores the whole result, so an exact replay by
# sequence answers exactly what it answered first, before or after any other receipt or the finish.
# Pages are a transient read cache of that stored result in ``state_meta``,
# ``<prefix><execution_id>:<sequence>:<page>``: built on the first page read, dropped by the next
# receipt that is not a page read, at every terminal transition (``compact_terminal_receipts``) and
# when the session retires, and rebuilt from the stored receipt if read again.
ANNOTATION_PAGE_PREFIX = 'worker-annotations:'


def _page_key(execution_id, sequence, page):
    return f'{ANNOTATION_PAGE_PREFIX}{execution_id}:{sequence}:{page}'


def drop_annotation_pages(conn, execution_id):
    prefix = f'{ANNOTATION_PAGE_PREFIX}{execution_id}:'
    conn.execute("DELETE FROM state_meta WHERE key >= ? AND key < ?", (prefix, prefix + '\U0010ffff'))


def _split_pages(annotations):
    """Deterministic page boundaries: each page encodes to at most ``RECEIPT_ANNOTATION_PAGE_BYTES``."""
    pages, page, size = [], [], 2
    for item in annotations:
        text = len(json.dumps(item, ensure_ascii=True, allow_nan=False, separators=(',', ':'))) + 1
        if page and size + text > RECEIPT_ANNOTATION_PAGE_BYTES:
            pages.append(page)
            page, size = [], 2
        page.append(item)
        size += text
    pages.append(page)
    return pages


def wire_result(result, operation=None):
    """What the worker wire carries for a receipt result: inline when its annotations are short, else
    the result without them plus ``annotation_pages`` / ``annotation_count`` (read back with
    ``receipt.annotations``), so the reply stays small however many rows the receipt wrote."""
    annotations = result.get('annotations') if isinstance(result, dict) else None
    if operation == 'receipt.annotations' or not isinstance(annotations, list):
        return result  # a page is already bounded
    if len(json.dumps(annotations, ensure_ascii=True, allow_nan=False, separators=(',', ':'))) <= RECEIPT_ANNOTATION_PAGE_BYTES:
        return result
    compact = {key: value for key, value in result.items() if key != 'annotations'}
    return {**compact, 'annotation_pages': len(_split_pages(annotations)), 'annotation_count': len(annotations)}


def annotation_page(conn, execution_id, payload, *, cache=True):
    """``receipt.annotations`` with ``{"sequence", "page"}``: one page of a stored receipt's annotations,
    from the cache, else rebuilt from the stored receipt (the cache is written in this transaction
    unless ``cache`` is False: an exact replay of a page read, which may come after the execution is
    terminal and its pages were dropped, is served from the receipt without repopulating them)."""
    if set(payload) != {'sequence', 'page'} or type(payload['sequence']) is not int or type(payload['page']) is not int:
        raise AuthorityRefusal('invalid_params')
    sequence, page = payload['sequence'], payload['page']
    row = conn.execute('SELECT value FROM state_meta WHERE key=?', (_page_key(execution_id, sequence, page),)).fetchone()
    if row is not None:
        return {'annotations': json.loads(row[0])}
    stored = conn.execute('SELECT result_json FROM worker_receipts WHERE execution_id=? AND sequence=?',
                          (execution_id, sequence)).fetchone()
    result = json.loads(stored[0]) if stored is not None and stored[0] else None
    annotations = result.get('annotations') if isinstance(result, dict) else None
    if not isinstance(annotations, list):
        raise AuthorityRefusal('not_found', field='page')
    pages = _split_pages(annotations)
    if not 0 <= page < len(pages):
        raise AuthorityRefusal('not_found', field='page')
    if cache:
        conn.executemany('INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, ?)',
                         [(_page_key(execution_id, sequence, i), json.dumps(items, ensure_ascii=True, allow_nan=False))
                          for i, items in enumerate(pages)])
    return {'annotations': pages[page]}


from ..authority._runtime import _epoch, _json, _text

# The contract vocabulary keeps the one copy.
_MESSAGE_FIELDS = WORKER_MESSAGE_FIELDS


def _worker_append(holder, conn, session_id, payload):
    if set(payload) - {'messages', 'turn_lease_holder'} or 'messages' not in payload:
        raise AuthorityRefusal('invalid_params', field='payload',
                               detail='transcript.append takes messages and optionally turn_lease_holder')
    messages = payload['messages']
    if not isinstance(messages, list):
        raise AuthorityRefusal('invalid_params', field='messages', detail='must be a list')
    for n, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise AuthorityRefusal('invalid_params', field=f'messages[{n}]', detail='must be an object')
        unknown = sorted(set(msg) - _MESSAGE_FIELDS)
        if unknown:
            raise AuthorityRefusal('invalid_params', field=f'messages[{n}].{unknown[0]}',
                                   detail=f'unknown message field{"" if len(unknown) == 1 else "s"} {unknown}')
        if msg.get('role') not in ('user', 'assistant', 'system', 'tool'):
            raise AuthorityRefusal('invalid_params', field=f'messages[{n}].role',
                                   detail=f'unsupported role {msg.get("role")!r}')
        # Existing row annotations can adopt only rows in THIS transcript.
        if '_row_id' in msg and not conn.execute(
                'SELECT 1 FROM messages WHERE id=? AND session_id=?',
                (msg['_row_id'], session_id)).fetchone():
            raise AuthorityRefusal('permission_denied', field=f'messages[{n}]._row_id',
                                   detail='names a row outside this transcript')
    lease_holder = payload.get('turn_lease_holder')
    if lease_holder is not None:
        _text(lease_holder)
    from ..conversation._store.messages import _append_messages_in_transaction
    count = _append_messages_in_transaction(holder, conn, session_id, messages, turn_lease_holder=lease_holder)
    return {'count': count, 'annotations': row_annotations(messages)}


def _worker_turn(holder, conn, session_id, payload, operation):
    import time
    from ..authority.coordination import _claim_lease_row
    from ..conversation._store.compression import _session_turn_lease_key_on_conn
    from process_identity import holder_process_is_dead
    if set(payload) != {'holder', 'ttl_seconds'}:
        raise AuthorityRefusal('invalid_params', field='payload', detail='turn leases take holder and ttl_seconds')
    lease_holder = _text(payload['holder'], 'holder')
    ttl = payload.get('ttl_seconds', 300)
    if type(ttl) not in (float, int) or not 0.1 <= ttl <= 3600:
        raise AuthorityRefusal('invalid_params', field='ttl_seconds', detail='must be within 0.1..3600 seconds')
    key = _session_turn_lease_key_on_conn(holder, conn, session_id)
    now = time.time()
    if operation == 'turn.acquire':
        value = _claim_lease_row(conn, 'session_turn_leases', 'conversation_id', key,
            lease_holder, now, now + ttl,
            lambda h, e: float(e) <= now or holder_process_is_dead(h))[0]
    else:
        value = conn.execute('UPDATE session_turn_leases SET expires_at=? WHERE conversation_id=? AND holder=?',
                             (now + ttl, key, lease_holder)).rowcount > 0
    return {'value': value}


def _worker_usage(holder, conn, session_id, payload, *, auxiliary=False):
    from ..conversation._store.usage import (
        _MODEL_USAGE_FIELDS, _TOKEN_COUNTERS, _record_model_usage, _update_token_counts_in_transaction,
    )
    source = None
    if not auxiliary:
        # ``source`` is the worker platform (turn_usage.agent_session_source). A Desktop
        # managed worker passes ``gui``; created_surface maps that to ``desktop``. The row
        # is usually stamped at admission. A compression child can still be NULL (or an
        # auxiliary-usage ``unknown``), and this worker never create_session's it, so fill
        # only an unset column, as the creator upsert does.
        raw = payload.get('source')
        source = raw if isinstance(raw, str) else None
        payload = {k: v for k, v in payload.items() if k != 'source'}
    allowed = (_MODEL_USAGE_FIELDS - {'billing_mode', 'actual_cost_usd', 'cost_status', 'cost_source'} | {'task'}) if auxiliary else (_MODEL_USAGE_FIELDS | {'pricing_version', 'absolute', 'task', 'prompt_cache_clock'})
    if set(payload) - allowed:
        bad = sorted(set(payload) - allowed)
        raise AuthorityRefusal('invalid_params', field=f'payload.{bad[0]}', detail='unexpected usage field')
    for key, value in payload.items():
        if key in (*_TOKEN_COUNTERS, 'api_call_count'):
            valid = type(value) is int and 0 <= value <= 2**53
        elif key in ('estimated_cost_usd', 'actual_cost_usd'):
            valid = value is None or (type(value) in (int, float) and 0 <= value <= 1e12)
        elif key == 'absolute':
            valid = type(value) is bool
        else:
            valid = value is None or (isinstance(value, str) and len(value) <= 4096)
        if not valid:
            raise AuthorityRefusal('invalid_params', field=key, detail='value outside the usage field range')
    if auxiliary:
        if not payload.get('task'):
            raise AuthorityRefusal('invalid_params', field='task', detail='auxiliary usage must name its task')
        usage_kwargs: dict[str, Any] = {'api_call_count': 1, **payload}
        _record_model_usage(holder, conn, session_id, **usage_kwargs)
    else:
        if payload.get('prompt_cache_clock') is not None:
            from ._context import stamp_cache_generation
            payload = dict(payload, prompt_cache_clock=stamp_cache_generation(conn, session_id,
                                                                              payload['prompt_cache_clock']))
        _update_token_counts_in_transaction(holder, conn, session_id, **payload)
        # The managed worker's platform is the policy label (gui), not the in-process
        # agent surface (desktop). Stamp the same created_surface the insert uses.
        from session_rules.surfaces import created_surface
        from ..conversation._store.compression import _UNSET_CREATED_SQL, stamp_compression_ancestors
        surfaced = created_surface(source)
        if surfaced:
            conn.execute(
                "UPDATE sessions SET created_source=? WHERE id=? AND "
                + _UNSET_CREATED_SQL.format(col="created_source"),
                (surfaced, session_id))
            stamp_compression_ancestors(conn, session_id)
    return {'value': None}


def _worker_finish(holder, conn, session_id, payload):
    if payload:
        raise AuthorityRefusal('invalid_params', field='payload', detail='execution.finish takes no parameters')
    return {'status': 'terminal'}


def _worker_tool_dispatch(holder, conn, session_id, payload):
    """Writes nothing: the receipt the transaction stores is the evidence (``worker_tool_dispatches``)."""
    import time
    if not isinstance(payload, dict) or set(payload) != {'tool_call_id', 'tool_name'}:
        raise AuthorityRefusal('invalid_params')
    return {'tool_dispatch': {'session_id': session_id, 'tool_call_id': _text(payload['tool_call_id']),
                              'tool_name': _text(payload['tool_name']), 'dispatched_at': time.time()}}


def worker_tool_dispatches(holder, session_id):
    """The ``tool.dispatch`` receipts of the executions now on ``session_id``, by execution then sequence."""
    with holder._read_ctx() as conn:
        rows = conn.execute(
            "SELECT r.execution_id, r.sequence, r.result_json, w.generation FROM worker_executions w "
            "JOIN worker_receipts r ON r.execution_id=w.execution_id WHERE w.session_id=? "
            "AND json_valid(r.result_json) AND json_type(r.result_json, '$.tool_dispatch')='object' "
            "ORDER BY r.execution_id, r.sequence", (session_id,)).fetchall()
    return [dict(json.loads(row[2])['tool_dispatch'], execution_id=row[0], sequence=row[1], generation=row[3])
            for row in rows]


def mutate_worker_execution(holder, *, epoch, execution_id, session_id, generation,
                            sequence, operation, payload):
    """One closed durable mutation and receipt; never call a self-committing API here."""
    from ._context import worker_prompt, worker_row_role, worker_sidecars, worker_tail_role, worker_tool_names
    from ._compression import WORKER_COMPRESSION_HANDLERS
    from ._lifecycle import WORKER_LIFECYCLE_HANDLERS
    handlers = {
        **WORKER_LIFECYCLE_HANDLERS,
        **WORKER_COMPRESSION_HANDLERS,
        'session.prompt': worker_prompt,
        'session.sidecars': worker_sidecars,
        'session.tools': worker_tool_names,
        'session.tail_role': worker_tail_role,
        'session.row_role': worker_row_role,
        'transcript.append': _worker_append,
        # Read-only: one page of a stored receipt's annotations (``wire_result``); keyed by this execution.
        'receipt.annotations': lambda holder, conn, sid, p: annotation_page(conn, execution_id, p),
        'execution.finish': _worker_finish,
        'tool.dispatch': _worker_tool_dispatch,
        'usage.main': _worker_usage,
        'usage.auxiliary': lambda holder, conn, sid, p: _worker_usage(holder, conn, sid, p, auxiliary=True),
        **{name: (lambda holder, conn, sid, p, op=name: _worker_turn(holder, conn, sid, p, op))
           for name in ('turn.acquire', 'turn.renew')},
    }
    return apply_worker_receipt(holder, epoch=epoch, execution_id=execution_id, session_id=session_id,
                                generation=generation, sequence=sequence, operation=operation,
                                payload=payload, handlers=handlers)


def apply_worker_receipt(holder, *, epoch, execution_id, session_id, generation, sequence,
                         operation, payload, handlers):
    """The one worker receipt transaction every ``worker.persist`` family shares.

    An exact (execution, sequence, digest) retry returns the stored result; otherwise the
    epoch, assignment, live status and next sequence are fenced, ``handlers[operation]`` runs on
    the transaction connection (it must not commit), and its result is stored as the receipt.
    ``execution.finish`` is the only operation that makes the execution terminal.
    """
    from ._compression import worker_receipt_assignment
    if type(sequence) is not int or sequence < 1 or not isinstance(operation, str) or operation not in handlers:
        raise AuthorityRefusal('invalid_params')
    encoded = _json(payload)
    if len(encoded.encode('utf-8', errors='surrogatepass')) > RECEIPT_PAYLOAD_MAX_BYTES:
        raise AuthorityRefusal('invalid_params')
    digest = admission_fingerprint(canonical_target=session_id,
                                  payload={'operation': operation, 'payload': json.loads(encoded)})
    def write(conn):
        _epoch(conn, epoch)
        row = worker_receipt_assignment(conn, execution_id, session_id, generation, sequence, digest)
        if row['owner_epoch'] != epoch:
            raise AuthorityRefusal('stale_epoch')
        old = conn.execute('SELECT * FROM worker_receipts WHERE execution_id=? AND sequence=?',
                           (execution_id, sequence)).fetchone()
        if old is not None:
            if old['payload_digest'] != digest:
                raise AuthorityRefusal('admission_conflict')
            from ._runtime_workers import retired_receipt
            if retired_receipt(old['result_json']):
                raise AuthorityRefusal('stale_generation')  # a terminal execution's read copy
            if operation == 'receipt.annotations':
                return annotation_page(conn, execution_id, json.loads(encoded), cache=False)  # served again, not stored twice
            return json.loads(old['result_json'])
        if row['status'] not in ('registered', 'running'):
            raise AuthorityRefusal('stale_generation')
        if sequence != row['last_sequence'] + 1:
            raise AuthorityRefusal('invalid_params')
        # Each SQLite retry gets fresh rows; rolled-back annotations must not escape.
        changes = conn.total_changes
        result = handlers[operation](holder, conn, session_id, json.loads(encoded))
        # The CAS fence moves only when the handler changed durable state (or the execution
        # closes): a read-only receipt (context, history, lineage, lifecycle) must not make a
        # client's mutation built on the pre-read revision fail revision_conflict.
        changed = (conn.total_changes != changes and operation != 'receipt.annotations'  # a page read only fills its cache
                   or operation == 'execution.finish')
        if operation == 'receipt.annotations':
            stored = json.dumps({'annotation_page': json.loads(encoded)})  # the page itself stays in its cache
        else:
            drop_annotation_pages(conn, execution_id)  # the previous receipt's page cache is done with
            stored = json.dumps(result, ensure_ascii=True, allow_nan=False)
        wire = len(json.dumps(wire_result(result, operation), ensure_ascii=True, allow_nan=False))
        if wire > RECEIPT_RESULT_MAX_BYTES:
            # Raised inside the write: the handler's rows roll back with it, the sequence is not
            # consumed, and no reply the worker could never receive (or replay) is committed (#150588).
            raise AuthorityRefusal('receipt_result_too_large', field='result',
                                   detail=f'{operation} reply {wire} bytes')
        conn.execute('INSERT INTO worker_receipts(execution_id,sequence,payload_digest,result_json) VALUES(?,?,?,?)',
                     (execution_id, sequence, digest, stored))
        conn.execute("UPDATE worker_executions SET last_sequence=?,status=? WHERE execution_id=?",
                     (sequence, 'terminal' if operation == 'execution.finish' else 'running', execution_id))
        if changed:
            conn.execute('UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?', (session_id,))
        if operation == 'execution.finish':
            from ._runtime_workers import compact_terminal_receipts
            # Close writes, not the admission: a still-live detached producer can replay
            # this exact receipt after handoff until admission settlement clears it.
            compact_terminal_receipts(conn, execution_id, keep_detached_reservation=True)
        return result
    return holder._execute_write(write, patience_s=holder._TRANSCRIPT_WRITE_PATIENCE_S)
