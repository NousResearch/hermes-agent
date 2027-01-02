"""Presentation settlement fenced by session and silence-hold ownership."""
import threading

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import _decode_display_metadata, _encode_display_metadata
from persistence.sqlite.conversation._store.reply_clock import recompute
from persistence.sqlite.conversation._store.reply_hold_rows import held_row_parts
from persistence.sqlite.conversation._store.sql_common import _id_chunks, _in_one_read, _placeholders

_OF_TURN_SQL = ("role = 'assistant' AND (active = 1 OR compacted = 1) AND json_valid(display_metadata) "
                "AND (json_extract(display_metadata, '$.pending_silence_turn') = ? "
                "OR json_extract(display_metadata, '$.settled_silence_turn') = ?)")

_REPAIRED_HOLDS_KEY = "reply_holds_added_by_repair"  # how many times, in the whole store
_CHECKED_LOCK = threading.Lock()
_MAX_CHECKED = 10_000  # segments remembered per open store


def settle_reply_visibility(holder: StoreHolder, session_id: str, message_id: int | None, *, turn_id: str, hidden: bool) -> bool:
    """Settle one addressed row, or every hold-owned row of the exact turn.

    The rows are found on a reader: no index knows them, so the search reads the whole segment, and most segments of
    a chat hold none. The write reads only those rows again, plus any appended since, and decides on what it finds."""
    if not turn_id:
        return False
    addressed = "" if message_id is None else " AND id = ?"
    address = () if message_id is None else (message_id,)

    def _find(conn):
        last = conn.execute("SELECT MAX(id) FROM messages WHERE session_id = ?", (session_id,)).fetchone()[0]
        return last or 0, [row[0] for row in conn.execute(
            f"SELECT id FROM messages WHERE session_id = ?{addressed} AND {_OF_TURN_SQL}",
            (session_id, *address, turn_id, turn_id))]

    last_id, found = _in_one_read(holder, _find)
    if not found:
        return False

    def _do(conn):
        rows = [row for ids, params in ((f"id IN ({_placeholders(found)})", found), ("id > ?", (last_id,)))
                for row in conn.execute(
                    f"SELECT id, display_metadata, display_kind, role FROM messages WHERE session_id = ? AND {ids}{addressed} "
                    f"AND {_OF_TURN_SQL}", (session_id, *params, *address, turn_id, turn_id)).fetchall()]
        if not rows:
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
        if any(row[3] == 'assistant' for row in rows):  # a settled reply may now count as finished
            recompute(conn, session_id)
        return True
    return holder._execute_write(_do)


def pending_reply_holds(holder: StoreHolder, session_id: str) -> tuple[tuple[str, str], ...]:
    """Only ownership addresses, not transcript bodies; bounded to this stored segment.

    Asked of every segment before each turn. The first time per open store the rows listed as held are read, and the
    ones no list covers yet (:mod:`reply_hold_rows`). After that only its new rows and the holds still known are: a
    hold arrives on a new row (ids are never reused). The one write that adds a hold to an existing row
    (:func:`repair_reply_hold`) counts itself in the same transaction, and a segment checked before that count
    starts over."""
    entry = holder.checked_reply_holds.get(session_id)

    def _read(conn):
        # In the snapshot of the rows: a repair that commits after it leaves this check with the older count.
        counted = conn.execute("SELECT value FROM state_meta WHERE key = ?", (_REPAIRED_HOLDS_KEY,)).fetchone()
        repairs = counted[0] if counted else None
        remembered = entry is not None and entry[2] == repairs
        checked, known = entry[:2] if remembered else (0, ())
        last = conn.execute("SELECT MAX(id) FROM messages WHERE session_id = ?", (session_id,)).fetchone()[0] or 0
        parts = ([("id > ?", (checked,)), *((f"id IN ({_placeholders(ids)})", ids) for ids in _id_chunks(known))]
                 if remembered else held_row_parts(conn, session_id))
        # Hidden or shown, taken back or not: a known hold is read again, so a change of those is seen next time.
        return (max(checked, last), repairs), {
            row[0]: row[1:] for ids, params in parts for row in conn.execute(
                "SELECT id, json_extract(display_metadata, '$.pending_silence_turn'), "
                "json_extract(display_metadata, '$.silence_admission_id'), "
                "display_kind = 'hidden' AND (active = 1 OR compacted = 1) FROM messages "
                f"WHERE session_id = ? AND {ids} AND role = 'assistant' AND json_valid(display_metadata) "
                "AND json_type(display_metadata, '$.pending_silence_turn') = 'text' "
                "AND json_type(display_metadata, '$.silence_admission_id') = 'text'", (session_id, *params))}

    (through, repairs), holds = _in_one_read(holder, _read)
    with _CHECKED_LOCK:
        if holder.checked_reply_holds.get(session_id) is entry:  # else another check, maybe of a newer snapshot, won
            if len(holder.checked_reply_holds) >= _MAX_CHECKED:
                holder.checked_reply_holds.clear()
            holder.checked_reply_holds[session_id] = (through, tuple(holds), repairs)
    return tuple(dict.fromkeys((turn, admission) for _id, (turn, admission, held) in sorted(holds.items()) if held))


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
        if metadata.get('settled_silence_turn') == incoming['pending_silence_turn']:
            return  # the turn was decided and shown; the live copy still carries the hold it was written with
        conn.execute("INSERT INTO state_meta (key, value) VALUES (?, '1') ON CONFLICT(key) DO UPDATE "
                     "SET value = CAST(value AS INTEGER) + 1", (_REPAIRED_HOLDS_KEY,))
        metadata.update({key: incoming[key] for key in ('pending_silence_turn', 'silence_admission_id') if key in incoming})
    elif (metadata.get('pending_silence_turn') and serialized['display_kind'] == 'hidden'
          and not incoming.get('pending_silence_turn')):
        metadata.pop('pending_silence_turn', None)
        metadata.pop('silence_admission_id', None)
    else:
        return
    conn.execute('UPDATE messages SET display_kind=?, display_metadata=? WHERE id=? AND session_id=?',
                 ('hidden', _encode_display_metadata(metadata), message_id, session_id))
