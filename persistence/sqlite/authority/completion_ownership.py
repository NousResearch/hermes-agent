"""Admission-owned completions retain only bounded results and public child state after ledger pruning."""

from collections.abc import Mapping
import json

from persistence.authority.completion_ownership import (
    MAX_OWNED_COMPLETIONS, MAX_ROOM_CHILDREN, OWNED_TASK_FIELD,
    completion_summary, finish_rows, indexes, terminal_status,
)
from persistence.core.errors import AuthorityRefusal

from .._backend import translated

_ACTIVE_STATES = ("queued", "running")


def _has_schema(conn):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='room_delegation_results'").fetchone() is not None


def _create_schema(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS room_delegation_results (
        delegation_id TEXT PRIMARY KEY,
        parent_admission_id TEXT NOT NULL REFERENCES session_admissions(admission_id) ON DELETE CASCADE,
        dispatched_at REAL NOT NULL,
        children_json TEXT NOT NULL DEFAULT '[]',
        result_text TEXT)""")
    conn.execute("""CREATE INDEX IF NOT EXISTS idx_room_delegation_parent
        ON room_delegation_results(parent_admission_id, delegation_id)""")


def _transition_child(conn, unit_id, idx, allowed, new_state, slot, at):
    if type(idx) is not int:
        return
    row = conn.execute("SELECT children_json FROM room_delegation_results WHERE delegation_id=?", (unit_id,)).fetchone()
    if row is None:
        return
    children = json.loads(row[0])
    for child in children:
        if child[0] == idx and child[1] in allowed:
            child[1], child[slot] = new_state, at
            conn.execute("UPDATE room_delegation_results SET children_json=? WHERE delegation_id=?",
                         (json.dumps(children, separators=(",", ":")), unit_id))
            return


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
    row_count, child_count = conn.execute(
        "SELECT count(*), coalesce(sum(json_array_length(children_json)), 0) "
        "FROM room_delegation_results WHERE parent_admission_id=?", (owner.admission_id,)).fetchone()
    if row_count >= MAX_OWNED_COMPLETIONS:
        raise AuthorityRefusal("queue_full", field="delegation_ids")
    # Cap public display rows independently of work; processes enroll no subagent children.
    selected = () if isinstance(task, dict) and task.get("kind") == "process" else indexes(task)
    children = [[idx, "queued", None, None] for idx in selected[:max(0, MAX_ROOM_CHILDREN - child_count)]]
    conn.execute("INSERT INTO room_delegation_results(delegation_id,parent_admission_id,dispatched_at,children_json) VALUES (?,?,?,?)",
                 (unit_id, owner.admission_id, dispatched_at, json.dumps(children, separators=(",", ":"))))


def settle(conn, unit_id, at, state, event, result):
    """Settle an owned completion after its ledger update succeeds."""
    # A retry cannot replace the result or the last observed child states.
    row = conn.execute("SELECT children_json FROM room_delegation_results WHERE delegation_id=? AND result_text IS NULL",
                       (unit_id,)).fetchone()
    if row is not None:
        children = json.loads(row[0])
        active = [child[0] for child in children if child[1] in _ACTIVE_STATES]
        if active:
            finished = dict(finish_rows(active, result, state))
            for child in children:
                if child[0] in finished:
                    child[1], child[3] = finished[child[0]], at
        conn.execute("UPDATE room_delegation_results SET result_text=?, children_json=? WHERE delegation_id=? AND result_text IS NULL",
                     (completion_summary(event if isinstance(event, dict) else {}), json.dumps(children, separators=(",", ":")), unit_id))
    # A process uses the ledger to recover a lost producer. Its durable report
    # lives with the admission and should not spend a delegation history slot.
    conn.execute("DELETE FROM async_delegations WHERE delegation_id=? AND json_extract(task_json,'$.kind')='process'", (unit_id,))


def finish_child(conn, unit_id, at, entry):
    if _has_schema(conn) and isinstance(entry, Mapping):
        _transition_child(conn, unit_id, entry.get("task_index"), _ACTIVE_STATES, terminal_status(entry.get("status")), 3, at)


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
        def read(conn):
            if not _has_schema(conn):
                return ()
            rows = conn.execute("""SELECT r.delegation_id, r.children_json
                FROM room_delegation_results r JOIN session_admissions a ON a.admission_id=r.parent_admission_id
                WHERE a.target_session_id=? AND r.parent_admission_id=? ORDER BY r.dispatched_at, r.delegation_id""",
                (session_id, admission_id))
            return tuple((unit, idx, state, start, end)
                         for unit, raw in rows for idx, state, start, end in json.loads(raw))[:MAX_ROOM_CHILDREN]

        with translated():
            return self._ledger_read(read)

    def record_unit_child_started(self, *, delegation_id, task_index, at):
        def write(conn):
            if _has_schema(conn):
                _transition_child(conn, delegation_id, task_index, ("queued",), "running", 2, at)

        with translated():
            self._ledger_write(write)
