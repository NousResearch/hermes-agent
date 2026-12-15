"""Admission-owned completions retain only bounded results after ledger pruning."""

from persistence.authority.completion_ownership import MAX_OWNED_COMPLETIONS, OWNED_TASK_FIELD, completion_summary
from persistence.core.errors import AuthorityRefusal

from .._backend import translated
from . import room_child_activity


def _has_schema(conn):
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='room_delegation_results'"
    ).fetchone() is not None


def _create_schema(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS room_delegation_results (
        delegation_id TEXT PRIMARY KEY,
        parent_admission_id TEXT NOT NULL REFERENCES session_admissions(admission_id) ON DELETE CASCADE,
        result_text TEXT)""")
    conn.execute("""CREATE INDEX IF NOT EXISTS idx_room_delegation_parent
        ON room_delegation_results(parent_admission_id, delegation_id)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS room_child_activity (
        delegation_id TEXT NOT NULL REFERENCES room_delegation_results(delegation_id) ON DELETE CASCADE,
        task_index INTEGER NOT NULL, status TEXT NOT NULL,
        dispatched_at REAL NOT NULL, started_at REAL, completed_at REAL,
        PRIMARY KEY(delegation_id,task_index))""")


def owns(conn, unit_id):
    return _has_schema(conn) and conn.execute("""
        SELECT 1 FROM room_delegation_results WHERE delegation_id=?
        UNION ALL
        SELECT 1 FROM async_delegations WHERE delegation_id=? AND json_extract(task_json, ?) IS TRUE
        LIMIT 1""", (unit_id, unit_id, '$.' + OWNED_TASK_FIELD)).fetchone() is not None


def enroll(conn, unit_id, owner, task, dispatched_at):
    if owns(conn, unit_id) or (owner is not None and conn.execute(
            "SELECT 1 FROM async_delegations WHERE delegation_id=?", (unit_id,)).fetchone()):
        raise AuthorityRefusal("admission_conflict", field="delegation_id")
    if owner is None:
        return
    parent = conn.execute("""SELECT 1 FROM session_admissions WHERE
        target_session_id=? AND admission_id=? AND generation=? AND status='started'""",
        (owner.session_id, owner.admission_id, owner.generation)).fetchone()
    if parent is None:
        raise AuthorityRefusal("stale_generation")
    if not _has_schema(conn):
        _create_schema(conn)
    if conn.execute("SELECT count(*) FROM room_delegation_results WHERE parent_admission_id=?",
                    (owner.admission_id,)).fetchone()[0] >= MAX_OWNED_COMPLETIONS:
        raise AuthorityRefusal("queue_full", field="delegation_ids")
    conn.execute("INSERT INTO room_delegation_results(delegation_id,parent_admission_id) VALUES (?,?)",
                 (unit_id, owner.admission_id))
    if not isinstance(task, dict) or task.get("kind") != "process":
        room_child_activity.enroll(conn, owner.admission_id, unit_id, task, dispatched_at)


def settle(conn, unit_id, at, state, event, result):
    """Settle an owned completion after its ledger update succeeds."""
    # A retry cannot replace the result or the last observed child states.
    if conn.execute("UPDATE room_delegation_results SET result_text=? WHERE delegation_id=? AND result_text IS NULL",
                    (completion_summary(event if isinstance(event, dict) else {}), unit_id)).rowcount:
        room_child_activity.finish(conn, unit_id, at, overall=state, result=result)
    # A process uses the ledger to recover a lost producer. Its durable report
    # lives with the admission and should not spend a delegation history slot.
    conn.execute("DELETE FROM async_delegations WHERE delegation_id=? AND json_extract(task_json,'$.kind')='process'",
                 (unit_id,))


def finish_child(conn, unit_id, at, entry):
    if _has_schema(conn):
        room_child_activity.finish(conn, unit_id, at, entry=entry)


def withdraw(conn, unit_id):
    if _has_schema(conn):
        conn.execute("DELETE FROM room_delegation_results WHERE delegation_id=? AND result_text IS NULL", (unit_id,))


class CompletionOwnershipVerbs:
    def _ledger_read(self, read):
        raise NotImplementedError

    def _ledger_write(self, fn):
        raise NotImplementedError

    def room_delegations(self, *, session_id, admission_id, results=False):
        field = "r.result_text" if results else "NULL"

        def read(conn):
            if not _has_schema(conn):
                return ()
            rows = conn.execute(f"""SELECT r.delegation_id, r.result_text IS NOT NULL, {field}
                FROM room_delegation_results r JOIN session_admissions a ON a.admission_id=r.parent_admission_id
                WHERE a.target_session_id=? AND r.parent_admission_id=? ORDER BY r.delegation_id""",
                (session_id, admission_id))
            return tuple((key, bool(ready), text) for key, ready, text in rows)

        with translated():
            return self._ledger_read(read)

    def room_child_rows(self, *, session_id, admission_id):
        with translated():
            return self._ledger_read(lambda conn: room_child_activity.read(conn, session_id, admission_id)
                                     if _has_schema(conn) else ())

    def record_unit_child_started(self, *, delegation_id, task_index, at):
        def write(conn):
            if _has_schema(conn):
                room_child_activity.start(conn, delegation_id, task_index, at)

        with translated():
            self._ledger_write(write)
