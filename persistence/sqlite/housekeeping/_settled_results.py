"""The compaction of settled results that live sessions keep past the retry horizon, a module function on the open
connection. The compaction itself is the conversation store's (``conversation._store.retirement``)."""

from __future__ import annotations

import json
import time

from persistence.authority.vocabulary import STEERING

from ..conversation._store.retirement import _compact_result
from ..conversation._store.terminal import RESULT_PREFIX
from ..gateway._routes import RETRY_HORIZON_S

__all__ = ["compact_settled_results", "settled_results_due"]

STATE_KEY = 'gateway.admission.result_compaction.v1'
MARK_INTERVAL_S = 3600
MAX_ROWS = 64
MAX_CHARS = 16 * 1024 * 1024


def _state(conn):
    saved = conn.execute('SELECT value FROM state_meta WHERE key=?', (STATE_KEY,)).fetchone()
    try:
        state = json.loads(saved[0])
        if (type(state['seq']) is int and isinstance(state['waiting'], dict)
                and all(isinstance(k, str) and k.isdigit() and (v is None or isinstance(v, (int, float)))
                        for k, v in state['waiting'].items())
                and all(isinstance(at, (int, float)) and type(top) is int for at, top in state['marks'])):
            return state
    except (TypeError, ValueError, KeyError):
        pass
    return {'marks': [], 'seq': 0, 'waiting': {}}


def _due(state, now, older_than):
    """``(mark due, the newest mark at least *older_than* old or None)``."""
    marks = state['marks']
    aged = [mark for mark in marks if mark[0] <= now - older_than]
    return not marks or now - marks[-1][0] >= MARK_INTERVAL_S, aged[-1] if aged else None


def _ready_waiting(state, now, older_than):
    cutoff = now - older_than
    return sorted(int(k) for k, settled_at in state['waiting'].items()
                  if settled_at is not None and settled_at <= cutoff and int(k) <= state['seq'])


def settled_results_due(conn, older_than=RETRY_HORIZON_S):
    """True when :func:`compact_settled_results` has a mark to record or a result to visit."""
    state, now = _state(conn), time.time()
    mark_due, aged = _due(state, now, older_than)
    return mark_due or (aged is not None and state['seq'] < aged[1]) or bool(_ready_waiting(state, now, older_than))


def _record_mark(conn, state, now):
    unsettled = {row[0] for row in conn.execute(
        "SELECT seq FROM session_admissions WHERE status!='terminal' OR outcome=?", (STEERING,))}
    top = conn.execute('SELECT COALESCE(MAX(seq), 0) FROM session_admissions').fetchone()[0]
    waiting = state['waiting']
    for key, settled_at in list(waiting.items()):
        seq = int(key)
        if seq in unsettled:
            waiting[key] = None
        elif settled_at is None:
            if conn.execute('SELECT 1 FROM session_admissions WHERE seq=?', (seq,)).fetchone() is None:
                del waiting[key]
            else:
                waiting[key] = now
    for seq in unsettled:
        if seq <= top:
            waiting.setdefault(str(seq), None)
    state['marks'].append([now, top])


def _compact_one(conn, seq):
    row = conn.execute('SELECT admission_id, status, outcome FROM session_admissions WHERE seq=?',
                       (seq,)).fetchone()
    if row is None:
        return 'gone', 0
    if row[1] != 'terminal' or row[2] == STEERING:
        return 'unsettled', 0
    size = conn.execute('SELECT length(value) FROM state_meta WHERE key=?',
                        (RESULT_PREFIX + row[0],)).fetchone()
    if size is None:
        return 'gone', 0
    try:
        _compact_result(conn, row[0])
    except (AttributeError, TypeError, ValueError):
        return 'gone', 0
    return 'compacted', size[0]


def compact_settled_results(conn, older_than=RETRY_HORIZON_S, *, max_rows=MAX_ROWS, max_chars=MAX_CHARS):
    """Compact the stored results of live sessions' admissions settled more than *older_than* seconds
    ago, as retirement compacts a deleted session's: the reply, flags and usage stay, the transcript
    copies go. Returns the number compacted: at most *max_rows*, and past the first no more than
    *max_chars* of stored text.

    An admission row carries no settlement time. A call at least ``MARK_INTERVAL_S`` after the last
    mark records one: the time, the newest admission and any currently unsettled admissions tracked
    once in ``waiting``. A result is compacted once a mark at least *older_than* old shows its
    admission settled, so it ages from the first mark after its settlement, and a turn in flight at
    a mark waits for the next one. Each settled admission is visited once."""
    now, state = time.time(), _state(conn)
    before = json.dumps(state)
    mark_due, aged = _due(state, now, older_than)
    if mark_due:
        _record_mark(conn, state, now)
        aged = _due(state, now, older_than)[1]
    compacted = spent = 0
    waiting = state['waiting']
    if aged is not None:
        state['marks'] = state['marks'][state['marks'].index(aged):]
        top = aged[1]
        fresh = [row[0] for row in conn.execute(
            "SELECT seq FROM session_admissions WHERE seq>? AND seq<=? AND status='terminal' "
            "AND (outcome IS NULL OR outcome!=?) ORDER BY seq LIMIT ?",
            (state['seq'], top, STEERING, max_rows))]
        queue = list(fresh)
        while queue and compacted < max_rows and not (compacted and spent >= max_chars):
            seq = queue.pop(0)
            state['seq'] = max(state['seq'], seq)
            if str(seq) in waiting:
                continue
            outcome, size = _compact_one(conn, seq)
            if outcome == 'unsettled':
                waiting[str(seq)] = None
            elif outcome == 'compacted':
                compacted, spent = compacted + 1, spent + size
        if not queue and len(fresh) < max_rows:
            state['seq'] = max(state['seq'], top)
    for seq in _ready_waiting(state, now, older_than):
        if compacted >= max_rows or (compacted and spent >= max_chars):
            break
        outcome, size = _compact_one(conn, seq)
        if outcome == 'unsettled':
            waiting[str(seq)] = None
            continue
        waiting.pop(str(seq), None)
        if outcome == 'compacted':
            compacted, spent = compacted + 1, spent + size
    after = json.dumps(state)
    if after != before:
        conn.execute('INSERT INTO state_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                     (STATE_KEY, after))
    return compacted
