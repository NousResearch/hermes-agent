"""Read-only branch boundaries, proven on the same SQLite transaction as the clone."""
import json

from persistence.core.errors import AuthorityRefusal

from ..conversation._store.messages import _check_transcript_write_guards
from ._runtime_guards import require_idle


def settled_ceiling(holder, conn, owner, target, *, progress=False):
    """A started canonical admission supplies a pre-execution transcript fence, not a live Agent."""
    sessions = (owner, target)
    turns = conn.execute("SELECT status,transcript_mark,transcript_target,target_session_id FROM session_admissions "
                         "WHERE target_session_id IN (?,?) AND status IN ('started','unknown')", sessions).fetchall()
    workers = conn.execute("SELECT status FROM worker_executions WHERE session_id IN (?,?) "
                           "AND status IN ('registered','running','unknown')", sessions).fetchall()
    if any(row['status'] == 'unknown' for row in [*turns, *workers]):
        raise AuthorityRefusal('unknown_execution')
    if workers or len(turns) > 1:
        raise AuthorityRefusal('session_busy')
    mark = turns[0]['transcript_mark'] if turns and turns[0]['target_session_id'] == owner else None
    if turns and mark is None:
        raise AuthorityRefusal('session_busy')
    if progress and turns and turns[0]['transcript_target'] != target:
        raise AuthorityRefusal('session_busy')
    # With no canonical claim, a lease could belong to a writer we cannot identify.
    _check_transcript_write_guards(holder, conn, target, None, reject_active_turn_lease=not turns,
                                  reject_active_compression_lock=True)
    return mark


def _tool_ids(encoded):
    calls = json.loads(encoded) if encoded else []
    if not isinstance(calls, list):
        raise AuthorityRefusal('invalid_params')
    ids = [call.get('id') for call in calls if isinstance(call, dict)]
    if len(ids) != len(calls) or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise AuthorityRefusal('invalid_params')
    return set(ids)


def validate_completed_prefix(conn, target, boundary):
    """Never clone an orphan result or a partial parallel call group."""
    waiting = set()
    rows = conn.execute('SELECT role,tool_calls,tool_call_id FROM messages '
                        'WHERE session_id=? AND active=1 AND id<=? ORDER BY id', (target, boundary))
    for row in rows:
        if row['role'] == 'tool':
            if row['tool_call_id'] not in waiting:
                raise AuthorityRefusal('invalid_params')
            waiting.remove(row['tool_call_id'])
        else:
            if waiting:
                raise AuthorityRefusal('invalid_params')
            if row['role'] == 'assistant':
                try:
                    waiting = _tool_ids(row['tool_calls'])
                except ValueError as exc:
                    raise AuthorityRefusal('invalid_params') from exc
    if waiting:
        raise AuthorityRefusal('invalid_params')


def check_branch_snapshot(holder, conn, owner, target, payload, boundary):
    if payload.get('snapshot') != 'completed':
        require_idle(holder, conn, [owner, target])
        return
    mark = settled_ceiling(holder, conn, owner, target)
    if mark is not None and boundary > mark:
        raise AuthorityRefusal('session_busy')
    validate_completed_prefix(conn, target, boundary)
