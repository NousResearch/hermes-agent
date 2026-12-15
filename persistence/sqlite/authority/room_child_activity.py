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
    return tuple(tuple(row) for row in conn.execute(
        """SELECT c.delegation_id,c.task_index,c.status,c.started_at,c.completed_at
           FROM room_delegation_results r JOIN room_child_activity c USING(delegation_id)
           JOIN session_admissions a ON a.admission_id=r.parent_admission_id
           WHERE a.target_session_id=? AND r.parent_admission_id=?
           ORDER BY c.dispatched_at,c.delegation_id,c.task_index LIMIT ?""",
        (sid, admission, MAX_ROOM_CHILDREN),
    ))
