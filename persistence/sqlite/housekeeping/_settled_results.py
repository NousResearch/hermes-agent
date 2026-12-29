"""The compaction of settled results that live sessions keep past the retry horizon, a module function on the open
connection. The compaction itself is the conversation store's (``conversation._store.retirement``)."""

from __future__ import annotations

import json
import time

from persistence.authority.vocabulary import RETRY_HORIZON_S, STEERING

from ..conversation._store.retirement import _compact_result
from ..conversation._store.terminal import ADMISSION_PREFIX, RESULT_PREFIX

__all__ = ["compact_settled_results", "settled_results_due"]

STATE_KEY = 'gateway.admission.result_compaction.v1'
MARK_INTERVAL_S = 3600
MAX_ROWS = 64
MAX_CHARS = 16 * 1024 * 1024
MAX_ORPHANS = 256


def _state(conn):
    """``{'marks': [[at, newest seq], ...], 'seq': cursor, 'waiting': {seq: None | settled_at}}``, empty when unset
    or unreadable."""
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (STATE_KEY,)).fetchone()
    try:
        state = json.loads(saved[0])
        if (type(state['seq']) is int and isinstance(state['marks'], list)
                and all(key.isdecimal() and (at is None or isinstance(at, (int, float)))
                        for key, at in state['waiting'].items())
                and all(isinstance(at, (int, float)) and type(top) is int for at, top in state['marks'])):
            return state
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return {'marks': [], 'seq': 0, 'waiting': {}}


def _due(state, now, older_than):
    """``(mark due, the newest mark at least *older_than* old or None)``."""
    marks = state['marks']
    aged = [mark for mark in marks if mark[0] <= now - older_than]
    return not marks or now - marks[-1][0] >= MARK_INTERVAL_S, aged[-1] if aged else None


def _ready_waiting(state, now, older_than):
    """The tracked admissions behind the cursor whose settling mark is at least *older_than* old."""
    return sorted(int(key) for key, at in state['waiting'].items()
                  if at is not None and at <= now - older_than and int(key) <= state['seq'])


def _orphaned_results(conn, limit):
    """Keys of stored results no lookup can reach: no ``session_admissions`` row and no retirement tombstone.

    Every reader resolves a result through its admission row, or through the tombstone retirement leaves, so a result
    with neither is dead weight that neither the compaction below (which walks admission rows) nor the tombstone
    reclaim (which follows tombstones) will ever visit. Inside one write transaction the test cannot race a settle
    (the row exists before its result is stored) or a retirement (the tombstone lands in the deleting transaction)."""
    start = len(RESULT_PREFIX) + 1
    return [key for key, in conn.execute(
        'SELECT m.key FROM state_meta m WHERE m.key GLOB ? '
        'AND NOT EXISTS (SELECT 1 FROM session_admissions a WHERE a.admission_id = substr(m.key, ?)) '
        'AND NOT EXISTS (SELECT 1 FROM state_meta t WHERE t.key = ? || substr(m.key, ?)) LIMIT ?',
        (RESULT_PREFIX + '*', start, ADMISSION_PREFIX, start, limit))]


def settled_results_due(conn, older_than=RETRY_HORIZON_S):
    """True when :func:`compact_settled_results` has a mark to record, a result to visit or an orphan to reap."""
    state, now = _state(conn), time.time()
    mark_due, aged = _due(state, now, older_than)
    return (mark_due or (aged is not None and state['seq'] < aged[1]) or bool(_ready_waiting(state, now, older_than))
            or bool(_orphaned_results(conn, 1)))


# Two arms, one per partial index (idx_session_admissions_open, idx_session_admissions_steering): the one-condition
# ``status != 'terminal' OR outcome = ...`` can use neither, so it read every admission ever stored, payloads
# included, while holding the writer. The literals must repeat the index predicates.
_UNSETTLED_SQL = ("SELECT seq FROM session_admissions WHERE status != 'terminal' UNION ALL "
                  f"SELECT seq FROM session_admissions WHERE status = 'terminal' AND outcome = '{STEERING}'")


def _record_mark(conn, state, now):
    """Append ``[now, newest seq]`` and track each unsettled admission once in ``waiting``: None while unsettled,
    then the time of the first mark that sees it settled. A row deleted while unsettled is dropped."""
    unsettled = {str(seq) for seq, in conn.execute(_UNSETTLED_SQL)}
    waiting = state['waiting']
    for key, at in list(waiting.items()):
        if key in unsettled:
            waiting[key] = None
        elif at is None:
            if conn.execute('SELECT 1 FROM session_admissions WHERE seq=?', (int(key),)).fetchone():
                waiting[key] = now
            else:
                del waiting[key]
    waiting.update(dict.fromkeys(unsettled - waiting.keys()))
    state['marks'].append([now, conn.execute('SELECT COALESCE(MAX(seq), 0) FROM session_admissions').fetchone()[0]])


def _compact(conn, admission_id):
    """Compact one stored result; its stored length, or 0 when there is none or it does not decode."""
    size = conn.execute('SELECT length(value) FROM state_meta WHERE key=?', (RESULT_PREFIX + admission_id,)).fetchone()
    if size is None:
        return 0
    try:
        _compact_result(conn, admission_id)
    except (AttributeError, TypeError, ValueError):
        return 0
    return size[0]


def compact_settled_results(conn, older_than=RETRY_HORIZON_S, *, max_rows=MAX_ROWS, max_chars=MAX_CHARS):
    """Compact the stored results of live sessions' admissions settled more than *older_than* seconds
    ago, as retirement compacts a deleted session's: the reply, flags and usage stay, the transcript
    copies go. Returns the number compacted: at most *max_rows*, stopping once *max_chars* of stored
    text are spent.

    Results that lost both their admission row and any retirement tombstone are unreachable, and are deleted
    (at most ``MAX_ORPHANS`` per call); they do not count in the return value.

    An admission row carries no settlement time. A call at least ``MARK_INTERVAL_S`` after the last
    mark records one: the time, the newest admission, and each unsettled admission tracked once in
    ``waiting``. A result is compacted once a mark at least *older_than* old shows its admission
    settled, so it ages from the first mark after its settlement, and a turn in flight at a mark
    waits for the next one. Each settled admission is visited once."""
    for key in _orphaned_results(conn, MAX_ORPHANS):
        conn.execute('DELETE FROM state_meta WHERE key=?', (key,))
    now, state = time.time(), _state(conn)
    before = json.dumps(state)
    mark_due, aged = _due(state, now, older_than)
    if mark_due:
        _record_mark(conn, state, now)
        aged = _due(state, now, older_than)[1]
    waiting, visited, compacted, spent = state['waiting'], 0, 0, 0

    def full():
        return visited >= max_rows or (compacted > 0 and spent >= max_chars)

    if aged is not None:
        state['marks'] = state['marks'][state['marks'].index(aged):]
        fresh = conn.execute(
            "SELECT seq, admission_id FROM session_admissions WHERE seq>? AND seq<=? AND status='terminal' "
            "AND outcome IS NOT ? ORDER BY seq LIMIT ?", (state['seq'], aged[1], STEERING, max_rows)).fetchall()
        for seq, admission_id in fresh:
            if full():
                break
            state['seq'] = seq
            if str(seq) not in waiting:
                visited += 1
                if size := _compact(conn, admission_id):
                    compacted, spent = compacted + 1, spent + size
        else:
            if len(fresh) < max_rows:
                state['seq'] = aged[1]
    for seq in _ready_waiting(state, now, older_than):
        if full():
            break
        visited += 1
        row = conn.execute("SELECT admission_id, status='terminal' AND outcome IS NOT ? FROM session_admissions "
                           "WHERE seq=?", (STEERING, seq)).fetchone()
        if row is not None and not row[1]:
            waiting[str(seq)] = None
            continue
        del waiting[str(seq)]
        if row is not None and (size := _compact(conn, row[0])):
            compacted, spent = compacted + 1, spent + size
    after = json.dumps(state)
    if after != before:
        conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                     (STATE_KEY, after))
    return compacted
