"""The terminal-admission key prefixes and the stored-result codec."""


import json
import zlib
from persistence.sqlite._state.keys import admission_fingerprint


RESULT_PREFIX = 'gateway.admission.result.v1.'


ADMISSION_PREFIX = 'gateway.terminal_admission.v1.'


IDENTITY_PREFIX = 'gateway.terminal_identity.v1.'


WORKER_PREFIX = 'gateway.terminal_worker.v1.'


_STORED = '_stored'


#: Rows at or above this many bytes are stored zlib-compressed (a BLOB behind ``_PACKED_MAGIC``).
#: Below it the row stays text: compression saves single-digit kilobytes there and costs a decode on
#: every read, while the megabytes live in the large rows.
COMPRESS_MIN_BYTES = 16 * 1024


#: Leading bytes of a compressed stored-result row. A row in this shape is NOT JSON: ``load_result``
#: inflates it before parsing, and every stored-result reader in this tree reads through
#: ``load_result``. An older release reading such a row sees bytes where it expects text (the same
#: upgrade-only direction ``encode_result``'s envelope already takes).
_PACKED_MAGIC = b'\x00hermz1\x00'


def compression_enabled() -> bool:
    """Whether a NEW stored result may be written compressed.

    ``sessions.compress_settled_results`` (default true) is one switch for the whole feature: it has to
    gate the producers as well as the backfill, because an operator who turns it off before upgrading
    is asking for rows their previous release can still read. Resolved against the profile in scope
    (the config loader caches); a settlement already costs tens of milliseconds, one cache-hit config
    read does not matter next to it.
    """
    try:
        from hermes_cli.config import load_config_readonly
        sessions = (load_config_readonly() or {}).get('sessions') or {}
    except Exception:  # no config in this process (a bare store test): keep the upgrade default
        return True
    return bool(sessions.get('compress_settled_results', True))


def store_result_text(text, *, compress=None):
    """The ``state_meta.value`` a stored result is written as: ``text`` unchanged, or a compressed
    BLOB when that is strictly smaller and compression is enabled for this profile.

    Lossless: inflating the BLOB yields exactly ``text``, so every reader that decodes through
    ``load_result`` observes the same stored result, byte for byte. With the switch off the row is
    written as plain text -- readable by every release, which is the point of the opt-out.
    """
    if compress is None:
        compress = compression_enabled()
    if not compress:
        return text
    raw = text.encode('utf-8') if isinstance(text, str) else bytes(text)
    if len(raw) < COMPRESS_MIN_BYTES:
        return text
    packed = _PACKED_MAGIC + zlib.compress(raw, 9)
    return packed if len(packed) < len(raw) else text


def result_text(value):
    """The JSON text of a stored result row, whichever shape it was stored in."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if raw.startswith(_PACKED_MAGIC):
            return zlib.decompress(raw[len(_PACKED_MAGIC):]).decode('utf-8')
        return raw.decode('utf-8')
    return value


def encode_result(result):
    """The stored row keeps the reply once. When the turn's closing assistant message carries
    exactly ``final_response``, its ``content`` is stored as null and the row gets
    ``_stored: {v: 1, reply_ref: <that message's index>}``. Retirement drops ``messages`` and
    keeps ``final_response``, so a deleted session's exact retry still has its reply. A result
    that already has ``_stored`` is stored whole with that value escaped as ``{v: 1, raw: ...}``."""
    if not isinstance(result, dict):
        return result
    if _STORED in result:
        return {**result, _STORED: {'v': 1, 'raw': result[_STORED]}}
    value = result.get('result')
    if not isinstance(value, dict) or not isinstance(value.get('messages'), list):
        return result
    reply, messages = value.get('final_response'), list(value['messages'])
    last = next((i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], dict)
                 and messages[i].get('role') == 'assistant'), None)
    if not (isinstance(reply, str) and reply and last is not None and messages[last].get('content') == reply):
        return result
    messages[last] = {**messages[last], 'content': None}
    return {**result, 'result': {**value, 'messages': messages}, _STORED: {'v': 1, 'reply_ref': last}}


def load_result(text):
    """Decode a stored result row. Only a row carrying ``encode_result``'s exact envelope is
    decoded (to the dict it encoded, key order included); every other row, including all rows
    written before it, is returned as stored.

    ``text`` may be the compressed BLOB ``store_result_text`` writes: it is inflated first, so a
    reader cannot tell a compressed row from the text row it was written as."""
    # Decodes in place: safe only because each call parses its own copy. A cache in front of this
    # must hand out copies, never the decoded dict itself.
    result = json.loads(result_text(text))
    if not isinstance(result, dict) or not isinstance(envelope := result.get(_STORED), dict):
        return result
    if envelope.keys() == {'v', 'raw'} and type(envelope['v']) is int and envelope['v'] == 1:
        result[_STORED] = envelope['raw']
        return result
    value, ref = result.get('result'), envelope.get('reply_ref')
    messages = value.get('messages') if isinstance(value, dict) else None
    if not (envelope.keys() == {'v', 'reply_ref'} and type(envelope['v']) is int and envelope['v'] == 1
            and type(ref) is int and isinstance(messages, list) and 0 <= ref < len(messages)
            and isinstance(value.get('final_response'), str) and isinstance(messages[ref], dict)
            and messages[ref].get('role') == 'assistant' and messages[ref].get('content', 0) is None):
        return result
    messages[ref] = {k: value['final_response'] if k == 'content' else v for k, v in messages[ref].items()}
    del result[_STORED]
    return result


def identity_key(principal_id, session_id, request_id):
    return IDENTITY_PREFIX + admission_fingerprint(canonical_target=session_id,
        payload={'principal': principal_id, 'request': request_id})
