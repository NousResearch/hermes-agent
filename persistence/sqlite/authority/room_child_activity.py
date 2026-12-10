"""Private writer helpers. The public table never contains prompts, paths or results."""

from persistence.authority.room_child_activity import (
    MAX_ROOM_CHILDREN,
    finish_rows,
    indexes,
    terminal_status,
)


def enroll(conn, admission, did, task, dispatched):
    selected = indexes(task)
    # Cap display rows independently of work. An observation limit never refuses an actual child.
    current = conn.execute(
        "SELECT count(*) FROM room_child_activity c JOIN room_delegation_results r USING(delegation_id) WHERE r.parent_admission_id=?",
        (admission,),
    ).fetchone()[0]
    for idx in selected[: max(0, MAX_ROOM_CHILDREN - current)]:
        conn.execute(
            """INSERT INTO room_child_activity(delegation_id,task_index,status,dispatched_at)
                        VALUES(?,?,'queued',?)""",
            (did, idx, dispatched),
        )


def start(conn, did, idx, at):
    conn.execute(
        """UPDATE room_child_activity SET status='running',started_at=?
                    WHERE delegation_id=? AND task_index=? AND status='queued'""",
        (at, did, idx),
    )


def finish(conn, did, at, entry=None, overall=None, result=None):
    if entry is not None:
        selected = [(entry.get("task_index"), terminal_status(entry.get("status")))]
    else:
        indices = [
            x[0]
            for x in conn.execute(
                """SELECT task_index FROM room_child_activity WHERE
                   delegation_id=? AND status IN ('queued','running')""",
                (did,),
            )
        ]
        selected = finish_rows(indices, result, overall)
    for idx, state in selected:
        conn.execute(
            """UPDATE room_child_activity SET status=?,completed_at=? WHERE delegation_id=? AND task_index=?
                        AND status IN ('queued','running')""",
            (state, at, did, idx),
        )


def read(conn, sid, admission):
    # Current rows retain the earliest observed child-level timestamps even after generic ledger pruning.
    projected = list(
        conn.execute(
            """SELECT c.dispatched_at,c.delegation_id,c.task_index,c.status,c.started_at,c.completed_at
                           FROM room_delegation_results r JOIN room_child_activity c USING(delegation_id)
                           JOIN session_admissions a ON a.admission_id=r.parent_admission_id
                           WHERE a.target_session_id=? AND r.parent_admission_id=?
                           ORDER BY c.dispatched_at,c.delegation_id,c.task_index LIMIT ?""",
            (sid, admission, MAX_ROOM_CHILDREN),
        )
    )
    if len(projected) < MAX_ROOM_CHILDREN:
        # Before child projection existed, a room receipt already named the exact admission.
        # Recover only identities/native states proven by that receipt, never other work in the same session.
        import json

        prior = conn.execute(
            """SELECT r.delegation_id,d.dispatched_at,d.completed_at,d.state,
                    json_extract(d.task_json,'$.is_batch'),json_extract(d.task_json,'$.task_indexes'),
                    json_array_length(d.task_json,'$.goals')
                    FROM room_delegation_results r JOIN session_admissions a ON a.admission_id=r.parent_admission_id
                    JOIN async_delegations d USING(delegation_id)
                    WHERE a.target_session_id=? AND r.parent_admission_id=?
                    AND NOT EXISTS(SELECT 1 FROM room_child_activity c WHERE c.delegation_id=r.delegation_id)
                    ORDER BY d.dispatched_at,d.delegation_id LIMIT ?""",
            (sid, admission, MAX_ROOM_CHILDREN),
        )
        for unit, dispatched, ended, state, batch, indices, count in prior:
            idxs = (
                (
                    json.loads(indices)
                    if indices
                    else range(min(count or 0, MAX_ROOM_CHILDREN))
                )
                if batch
                else (0,)
            )
            statuses = dict(
                conn.execute(
                    """SELECT json_extract(e.value,'$.task_index'),json_extract(e.value,'$.status')
                            FROM async_delegations d,json_each(d.result_json,'$.results') e
                            WHERE d.delegation_id=?""",
                    (unit,),
                )
            )
            for idx in idxs:
                if type(idx) is not int or idx < 0:
                    continue
                status = terminal_status(
                    statuses.get(idx, "unknown" if batch or ended is None else state)
                )
                projected.append(
                    (dispatched, unit, idx, status, None, None if batch else ended)
                )
                if len(projected) >= MAX_ROOM_CHILDREN:
                    break
            if len(projected) >= MAX_ROOM_CHILDREN:
                break
    return tuple(
        tuple(row)[1:] for row in sorted(projected, key=lambda r: (r[0], r[1], r[2]))
    )
