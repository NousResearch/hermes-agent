"""Exact-row presentation settlement for a held LOCAL reply."""
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import _decode_display_metadata, _encode_display_metadata


def settle_reply_visibility(holder: StoreHolder, session_id: str, message_id: int, *, turn_id: str, hidden: bool) -> bool:
    """Settle presentation only, fenced by exact row, session and pending turn."""
    def _do(conn):
        row = conn.execute("SELECT display_metadata, display_kind FROM messages WHERE id = ? AND session_id = ? "
                           "AND role = 'assistant' AND active = 1", (message_id, session_id)).fetchone()
        if row is None or not turn_id:
            return False
        metadata = _decode_display_metadata(row[0]) or {}
        kind = 'hidden' if hidden else None
        if metadata.get('pending_silence_turn') != turn_id:
            return metadata.get('settled_silence_turn') == turn_id and row[1] == kind
        if row[1] != 'hidden':
            return False
        metadata.pop('pending_silence_turn')
        metadata['settled_silence_turn'] = turn_id
        conn.execute("UPDATE messages SET display_kind = ?, display_metadata = ? WHERE id = ? AND session_id = ?",
                     (kind, _encode_display_metadata(metadata), message_id, session_id))
        return True
    return holder._execute_write(_do)
