"""Bound the settled-turn retry caches during retention pruning, independently of session deletion."""
import time

from persistence.authority.vocabulary import RETRY_HORIZON_S, STEERING
from ..conversation._store.sql_common import _sql_session_last_active_by_id
from ..conversation._store.terminal import ADMISSION_PREFIX, RESULT_PREFIX
from ..conversation._store.local import POLICY_PREFIX

TERMINAL_RECEIPT_KEEP = 32

# A settled turn's stored result answers one exact re-send of that turn (an API Idempotency-Key
# retry, a bot/cron delivery, a recovery that re-reads its own settlement). It is a retry cache,
# not history: the newest this many per session survive, and nothing for a session that has been
# quiet past the retry horizon. Only-written-up rows stayed forever — 45.5 MB of one store.
ADMISSION_RESULT_KEEP = 16


def reclaim_admission_results(conn, *, older_than=None):
    """Bound the per-turn result cache the same way the tombstones are bounded.

    Three reclaimed classes: a result with no settled admission and no tombstone still inside the
    horizon (nothing will ever read it), one whose session has been inactive past ``older_than``
    (no retry is left to answer; default: the tombstone's own ``RETRY_HORIZON_S``; the retention
    prune passes :func:`result_horizon_s`, so no result outlives its session's retention), and every
    result past the newest ``ADMISSION_RESULT_KEEP`` of its session. The newest results are
    untouched, so an in-flight retry still resolves byte-exact. A retired session keeps its
    compacted copy here until ``prune_retired_tombstones`` closes the horizon — that is the delete
    path's exact-retry answer, not this cache. The orphan clause therefore ages a tombstone on
    ``RETRY_HORIZON_S`` whatever ``older_than`` says: a shorter retention must not take the reply
    away from a tombstone that still stands.
    """
    prefix, cut = RESULT_PREFIX, len(RESULT_PREFIX) + 1
    now = time.time()
    cutoff = now - float(RETRY_HORIZON_S if older_than is None else older_than)

    conn.execute(
        "DELETE FROM state_meta WHERE key GLOB ? AND NOT EXISTS ("
        " SELECT 1 FROM session_admissions a WHERE a.status='terminal' AND a.admission_id=substr(state_meta.key,?))"
        " AND NOT EXISTS (SELECT 1 FROM state_meta t WHERE t.key=? || substr(state_meta.key,?)"
        "  AND CASE WHEN json_valid(t.value)"
        "           THEN COALESCE(json_extract(t.value,'$.retired_at') >= ?, 1) ELSE 1 END)",
        (prefix + '*', cut, ADMISSION_PREFIX, cut, now - float(RETRY_HORIZON_S)))
    # A compressed conversation keeps admitting on its root while its turns land on the tip the
    # claim recorded (``lineage_json``): either one's activity keeps the conversation's results.
    tip = "json_extract(a.lineage_json, '$[#-1]')"
    active = (f"MAX(COALESCE({_sql_session_last_active_by_id('a.target_session_id')}, 0), "
              f"COALESCE({_sql_session_last_active_by_id(tip)}, 0))")
    conn.execute(
        f"DELETE FROM state_meta WHERE key GLOB ? AND key IN ("
        f" SELECT m.key FROM state_meta m JOIN session_admissions a ON a.admission_id=substr(m.key,?)"
        f" WHERE a.status='terminal' AND a.outcome IS NOT ? AND {active} < ?)", (prefix + '*', cut, STEERING, cutoff))
    seen, victims = {}, []
    for key, session_id in conn.execute(
            "SELECT m.key, a.target_session_id FROM state_meta m JOIN session_admissions a"
            " ON a.admission_id=substr(m.key,?) WHERE m.key GLOB ? AND a.status='terminal' AND a.outcome IS NOT ?"
            " ORDER BY a.target_session_id, a.seq DESC", (cut, prefix + '*', STEERING)).fetchall():
        seen[session_id] = seen.get(session_id, 0) + 1
        if seen[session_id] > ADMISSION_RESULT_KEEP:
            victims.append((key,))
    conn.executemany('DELETE FROM state_meta WHERE key=?', victims)


# Floor of the retention-capped horizon: a turn settled a moment ago keeps its result for a
# client's prompt retry even under ``sessions.retention_days: 0``.
MIN_RESULT_HORIZON_S = 86400


def result_horizon_s(retention_days):
    """Exact-retry horizon of a stored result under session retention *retention_days*: never
    longer than the sessions it belongs to are kept, never longer than ``RETRY_HORIZON_S``."""
    return min(float(RETRY_HORIZON_S), max(float(retention_days) * 86400, MIN_RESULT_HORIZON_S))


def reclaim_worker_receipts(conn, *, older_than_days):
    """Reclaim the receipts no retry can still resolve, without touching an execution in flight.

    ``compact_terminal_receipts`` already drops a terminal execution's read *payloads*; the rows
    stayed, one per publication, forever — session retirement deletes only the executions of a
    session it is already deleting, and nothing else ages this table. A terminal execution keeps
    its newest ``TERMINAL_RECEIPT_KEEP`` receipts (the closing one still replays byte-exact); one
    whose session is inactive beyond ``older_than_days`` keeps none. ``registered``/``running``/
    ``unknown`` executions are skipped: their receipts are the retries in flight.

    ``older_than_days`` is the caller's retention window, not a second policy: the session that
    owns an execution is what prune measures, so its receipts die on the same clock.
    """
    conn.execute('DELETE FROM worker_receipts WHERE NOT EXISTS (SELECT 1 FROM worker_executions e '
                 'WHERE e.execution_id=worker_receipts.execution_id)')
    if older_than_days is not None:
        cutoff = time.time() - float(older_than_days) * 86400
        active = _sql_session_last_active_by_id('e.session_id')
        conn.execute(f"DELETE FROM worker_receipts WHERE execution_id IN (SELECT e.execution_id FROM "
                     f"worker_executions e WHERE e.status='terminal' AND COALESCE({active}, 0) < ?)", (cutoff,))
    over = conn.execute(
        "SELECT e.execution_id, MAX(r.sequence) FROM worker_executions e JOIN worker_receipts r "
        "ON r.execution_id=e.execution_id WHERE e.status='terminal' "
        "GROUP BY e.execution_id HAVING MAX(r.sequence) > ?", (TERMINAL_RECEIPT_KEEP,)).fetchall()
    for execution_id, last in over:
        conn.execute('DELETE FROM worker_receipts WHERE execution_id=? AND sequence<=?',
                     (execution_id, last - TERMINAL_RECEIPT_KEEP))


def reclaim_stranded_policies(conn):
    """Drop a creation receipt nothing routes to any more: no session of its key id and none of
    its current physical target. Retirement already deletes a policy with the target it names
    (:func:`retire_local_receipts`), so this only reaches rows an older release stranded — a
    policy whose conversation was deleted row-by-row, or one whose target was removed before
    retirement knew about it. A malformed receipt names nothing and no delete may touch it (an
    unrelated delete leaves such a row exactly as it was), so only a well-shaped receipt goes."""
    conn.execute(
        "DELETE FROM state_meta WHERE key GLOB ?"
        " AND CASE WHEN json_valid(value) THEN json_type(value, '$.entry') END = 'object'"
        " AND NOT EXISTS (SELECT 1 FROM sessions s WHERE s.id=substr(state_meta.key, ?))"
        " AND NOT EXISTS (SELECT 1 FROM sessions s WHERE s.id ="
        "  CASE WHEN json_valid(state_meta.value) THEN json_extract(state_meta.value, '$.entry.session_id') END)",
        (POLICY_PREFIX + '*', len(POLICY_PREFIX) + 1))
