"""The terminal-admission key prefixes and the stored-result codec."""


import json
from session_rules.turns import decode_content
from persistence.sqlite._state.keys import admission_fingerprint


RESULT_PREFIX = 'gateway.admission.result.v1.'


ADMISSION_PREFIX = 'gateway.terminal_admission.v1.'


IDENTITY_PREFIX = 'gateway.terminal_identity.v1.'


WORKER_PREFIX = 'gateway.terminal_worker.v1.'


# Top-level row key only ``encode_result`` writes. The row's top level is built by the gateway
# (``result``/``usage``), never by the agent or a message, so message fields can't collide with it.
_STORED = '_stored'


# Message fields a stored result keeps by reference when the turn's transcript row already holds
# them byte-exact (tool output, reasoning blobs, tool-call arguments: the bulk of a busy store's rows).
_REF_FIELDS = ('content', 'tool_calls', 'reasoning', 'reasoning_content', 'reasoning_details',
               'codex_reasoning_items', 'codex_message_items')
_JSON_COLUMNS = frozenset({'tool_calls', 'reasoning_details', 'codex_reasoning_items', 'codex_message_items'})
_REF_MIN_CHARS = 64  # a short field costs more as a reference than it saves
# Top-level key ``reference_transcript_rows`` hands to ``encode_result``, which moves it into the
# envelope. Like ``_STORED``, the row's top level is gateway-built, so nothing else writes it.
_ROW_REFS = '_row_refs'


def _transcript_rows(conn, row_ids):
    rows = {}
    ids = sorted(set(row_ids))
    for start in range(0, len(ids), 500):
        chunk = ids[start:start + 500]
        rows.update((row[0], row) for row in conn.execute(
            f"SELECT id, {', '.join(_REF_FIELDS)} FROM messages WHERE id IN ({','.join('?' * len(chunk))})",
            chunk).fetchall())
    return rows


def _row_field(row, field):
    """*field* of a transcript row as ``get_messages_as_conversation`` decodes it."""
    raw = row[1 + _REF_FIELDS.index(field)]
    if raw is None:
        return None
    if field == 'content':
        return decode_content(raw)
    if field in _JSON_COLUMNS:
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return raw
    return raw


def reference_transcript_rows(conn, result):
    """Store the turn's heavy message fields by reference to the transcript rows that hold them.

    The agent flushes every message of the turn to ``messages`` before it settles; each flushed
    dict carries its row (``_row_id`` with ``_db_persisted``). A field is referenced only when the
    row's stored value decodes to exactly the dict's value, so a read rebuilds the same message.
    Its slot keeps ``None`` (key order is unchanged) and ``_row_refs`` names the row and fields.
    Call it on the compacted, redacted copy settlement stores, in the settlement's transaction;
    a reader redacts what it reloads too (``gateway.session_results.admission_result``). A row
    rewritten later in place (a tool result the turn budget spilled) reloads as the transcript
    now holds it; a row that is gone (its session deleted: retirement drops ``messages`` first)
    reloads as ``None``. A turn whose rows were never flushed is stored by value, as before."""
    value = result.get('result') if isinstance(result, dict) else None
    if (not isinstance(value, dict) or not isinstance(messages := value.get('messages'), list)
            or _STORED in result):  # a producer's own ``_stored`` is stored whole (``encode_result``)
        return result
    owned = {i: row_id for i, m in enumerate(messages) if isinstance(m, dict) and m.get('_db_persisted')
             and type(row_id := m.get('_row_id')) is int and row_id > 0}
    if not owned:
        return result
    rows, refs, out = _transcript_rows(conn, owned.values()), [], list(messages)
    for i, row_id in owned.items():
        row, message = rows.get(row_id), messages[i]
        if row is None:
            continue
        # The reply stays where ``encode_result`` keeps it (``final_response``): a read without the
        # transcript (delivery after settlement, retirement) still has it.
        fields = [f for f in _REF_FIELDS if message.get(f) is not None
                  and not (f == 'content' and message[f] == value.get('final_response'))
                  and len(json.dumps(message[f], ensure_ascii=False, default=str)) > _REF_MIN_CHARS
                  and _row_field(row, f) == message[f]]
        if fields:
            out[i] = {k: None if k in fields else v for k, v in message.items()}
            refs.append([i, row_id, fields])
    if not refs:
        return result
    return {**result, 'result': {**value, 'messages': out}, _ROW_REFS: refs}


def _valid_refs(refs, messages):
    return isinstance(refs, list) and refs and isinstance(messages, list) and all(
        isinstance(ref, list) and len(ref) == 3 and type(ref[0]) is int and 0 <= ref[0] < len(messages)
        and type(ref[1]) is int and isinstance(ref[2], list) and ref[2] and isinstance(messages[ref[0]], dict)
        and all(f in _REF_FIELDS and f in messages[ref[0]] and messages[ref[0]][f] is None for f in ref[2])
        for ref in refs)


def _restore_refs(conn, messages, refs, transform):
    rows = _transcript_rows(conn, [ref[1] for ref in refs])
    for index, row_id, fields in refs:
        row = rows.get(row_id)
        if row is None:
            continue  # the row is gone: its fields stay None (documented on reference_transcript_rows)
        messages[index] = {k: transform(_row_field(row, k)) if k in fields else v
                           for k, v in messages[index].items()}


def encode_result(result):
    """The stored row keeps the reply once. When the turn's closing assistant message carries
    exactly ``final_response``, its ``content`` is stored as null and the row gets
    ``_stored: {v: 1, reply_ref: <that message's index>}``. Retirement drops ``messages`` and
    keeps ``final_response``, so a deleted session's exact retry still has its reply. A result
    that already has ``_stored`` is stored whole with that value escaped as ``{v: 1, raw: ...}``.
    Fields :func:`reference_transcript_rows` referenced ride the envelope as ``row_refs``."""
    if not isinstance(result, dict):
        return result
    refs = result.get(_ROW_REFS)
    result = {k: v for k, v in result.items() if k != _ROW_REFS}
    if _STORED in result:
        return {**result, _STORED: {'v': 1, 'raw': result[_STORED]}}
    value = result.get('result')
    if not isinstance(value, dict) or not isinstance(value.get('messages'), list):
        return result
    reply, messages = value.get('final_response'), list(value['messages'])
    envelope = {'v': 1, 'row_refs': refs} if _valid_refs(refs, messages) else {'v': 1}
    last = next((i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], dict)
                 and messages[i].get('role') == 'assistant'), None)
    if isinstance(reply, str) and reply and last is not None and messages[last].get('content') == reply:
        messages[last] = {**messages[last], 'content': None}
        envelope['reply_ref'] = last
    if len(envelope) == 1:
        return result
    return {**result, 'result': {**value, 'messages': messages}, _STORED: envelope}


def load_result(text, *, conn=None, transform=None):
    """Decode a stored result row. Only a row carrying ``encode_result``'s exact envelope is
    decoded (to the dict it encoded, key order included); every other row, including all rows
    written before it, is returned as stored. With *conn*, referenced message fields are reloaded
    from their transcript rows through *transform* (the storage redaction); without it they stay
    ``None`` (the reply and the result's own fields are always restored)."""
    # Decodes in place: safe only because each call parses its own copy. A cache in front of this
    # must hand out copies, never the decoded dict itself.
    result = json.loads(text)
    if not isinstance(result, dict) or not isinstance(envelope := result.get(_STORED), dict):
        return result
    if envelope.keys() == {'v', 'raw'} and type(envelope['v']) is int and envelope['v'] == 1:
        result[_STORED] = envelope['raw']
        return result
    value, ref, refs = result.get('result'), envelope.get('reply_ref', -1), envelope.get('row_refs')
    if not isinstance(value, dict) or not isinstance(messages := value.get('messages'), list):
        return result
    if not ('v' in envelope and envelope.keys() <= {'v', 'reply_ref', 'row_refs'} and len(envelope) > 1
            and type(envelope['v']) is int and envelope['v'] == 1
            and ('row_refs' not in envelope or _valid_refs(refs, messages))
            and ('reply_ref' not in envelope or (
                type(ref) is int and 0 <= ref < len(messages)
                and isinstance(value.get('final_response'), str) and isinstance(messages[ref], dict)
                and messages[ref].get('role') == 'assistant' and messages[ref].get('content', 0) is None))):
        return result
    if 'reply_ref' in envelope:
        messages[ref] = {k: value['final_response'] if k == 'content' else v for k, v in messages[ref].items()}
    if refs and conn is not None:
        _restore_refs(conn, messages, refs, transform or (lambda v: v))
    del result[_STORED]
    return result


def identity_key(principal_id, session_id, request_id):
    return IDENTITY_PREFIX + admission_fingerprint(canonical_target=session_id,
        payload={'principal': principal_id, 'request': request_id})
