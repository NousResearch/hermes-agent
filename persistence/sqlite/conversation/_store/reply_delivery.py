"""Presentation settlement fenced by session and silence-hold ownership."""
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import _decode_display_metadata, _encode_display_metadata


def settle_reply_visibility(holder: StoreHolder, session_id: str, message_id: int | None, *, turn_id: str, hidden: bool) -> bool:
    """Settle one addressed row, or every hold-owned row of the exact turn."""
    def _do(conn):
        rows = conn.execute(
            "SELECT id, display_metadata, display_kind FROM messages WHERE session_id = ? "
            "AND role = 'assistant' AND (active = 1 OR compacted = 1) AND (? IS NULL OR id = ?) "
            "AND json_valid(display_metadata) AND (json_extract(display_metadata, '$.pending_silence_turn') = ? "
            "OR json_extract(display_metadata, '$.settled_silence_turn') = ?)",
            (session_id, message_id, message_id, turn_id, turn_id)).fetchall()
        if not rows or not turn_id:
            return False
        kind = 'hidden' if hidden else None
        for row in rows:
            metadata = _decode_display_metadata(row[1]) or {}
            if metadata.get('pending_silence_turn') != turn_id:
                if metadata.get('settled_silence_turn') != turn_id or row[2] != kind:
                    return False
            elif row[2] != 'hidden':
                return False
        for row in rows:
            metadata = _decode_display_metadata(row[1]) or {}
            metadata.pop('pending_silence_turn', None)
            metadata['settled_silence_turn'] = turn_id
            conn.execute("UPDATE messages SET display_kind = ?, display_metadata = ? WHERE id = ? AND session_id = ?",
                         (kind, _encode_display_metadata(metadata), row[0], session_id))
        return True
    return holder._execute_write(_do)


def pending_reply_holds(holder: StoreHolder, session_id: str) -> tuple[tuple[str, str], ...]:
    """Only ownership addresses, not transcript bodies; bounded to this stored segment."""
    with holder._read_ctx() as conn:
        rows = conn.execute(
            "SELECT DISTINCT json_extract(display_metadata, '$.pending_silence_turn'), "
            "json_extract(display_metadata, '$.silence_admission_id') FROM messages WHERE session_id=? "
            "AND role='assistant' AND display_kind='hidden' AND (active=1 OR compacted=1) "
            "AND json_valid(display_metadata) AND json_type(display_metadata, '$.pending_silence_turn')='text' "
            "AND json_type(display_metadata, '$.silence_admission_id')='text'", (session_id,)).fetchall()
        return tuple((row[0], row[1]) for row in rows)


def repair_reply_hold(conn, session_id, target_row, serialized):
    """Transfer only silence ownership during content repair; retain reactions/backfills."""
    incoming = _decode_display_metadata(serialized['display_metadata']) or {}
    original = _decode_display_metadata(target_row['display_metadata']) or {}
    if not (incoming.get('pending_silence_turn') or original.get('pending_silence_turn')):
        return
    message_id = int(target_row['id'])
    row = conn.execute('SELECT display_kind, display_metadata FROM messages WHERE id=? AND session_id=?',
                       (message_id, session_id)).fetchone()
    metadata = _decode_display_metadata(row[1]) or {}
    if incoming.get('pending_silence_turn') and row[0] is None:
        metadata.update({key: incoming[key] for key in ('pending_silence_turn', 'silence_admission_id') if key in incoming})
    elif (metadata.get('pending_silence_turn') and serialized['display_kind'] == 'hidden'
          and not incoming.get('pending_silence_turn')):
        metadata.pop('pending_silence_turn', None)
        metadata.pop('silence_admission_id', None)
    else:
        return
    conn.execute('UPDATE messages SET display_kind=?, display_metadata=? WHERE id=? AND session_id=?',
                 ('hidden', _encode_display_metadata(metadata), message_id, session_id))
