"""Select the replayable part of the source's current durable turn without importing its execution."""
import time

from persistence.core.errors import AuthorityRefusal
from session_rules.turns import FAILED_TURN_DISPLAY_KIND

from ..conversation._store.messages import _append_messages_in_transaction
from ._branch_snapshot import _tool_ids, settled_ceiling, validate_completed_prefix

NOTICE = ('This branch omits unfinished output and pending tools. The source turn is separate; '
          'some source actions may already have run.')


def _safe_turn_end(rows, boundary):
    waiting = set()
    for index, row in enumerate(rows):
        if row['role'] == 'user' and index == 0:
            boundary = row['id']
            continue
        if row['role'] == 'assistant' and not waiting:
            try:
                waiting = _tool_ids(row['tool_calls'])
            except (AuthorityRefusal, ValueError):
                break
            if waiting:
                continue
        if row['role'] != 'tool' or row['tool_call_id'] not in waiting or row['effect_disposition'] == 'unknown':
            break
        waiting.remove(row['tool_call_id'])
        if not waiting:
            boundary = row['id']
    return boundary


def progress_boundary(holder, conn, owner, target):
    mark = settled_ceiling(holder, conn, owner, target, progress=True)
    if mark is None:
        tip = conn.execute('SELECT COALESCE(MAX(id),0) FROM messages WHERE session_id=? AND active=1', (target,)).fetchone()[0]
        validate_completed_prefix(conn, target, tip)
        return tip, False
    validate_completed_prefix(conn, target, mark)
    rows = conn.execute('SELECT id,role,tool_calls,tool_call_id,effect_disposition,_compressed_summary '
                        'FROM messages WHERE session_id=? AND active=1 AND id>? ORDER BY id', (target, mark)).fetchall()
    if any(row['_compressed_summary'] for row in rows):
        raise AuthorityRefusal('session_busy')
    # A final assistant text row isn't proof of completion; only results closing a full batch are replayable here.
    return _safe_turn_end(rows, mark), True


def mark_interrupted_fork(holder, conn, child):
    _append_messages_in_transaction(holder, conn, child, [
        {'role': 'assistant', 'content': NOTICE, 'timestamp': time.time(), 'display_kind': FAILED_TURN_DISPLAY_KIND}
    ])
