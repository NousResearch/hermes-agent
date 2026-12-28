"""Parks that wait on time: the ``scheduled`` park, whose wake deadline
``schedule_task`` resolves at park time, and the ``transient`` block, retried on
a growing delay. The dispatcher tick (``recompute_ready``) wakes both.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached
late-bound via ``_kb`` (import-cycle breaking).
"""

from __future__ import annotations

import datetime
import json
import re
import sqlite3
from typing import Any, Optional

from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_time import get_timezone

# ``unblocked`` payload reason when a park's own timer woke it (an operator's unblock carries none).
SCHEDULED_WAKE_REASON = "scheduled deadline elapsed"

# The marker grammar ``kanban_schedule`` documents. Explicit rather than
# permissive: a near-miss spelling must never turn a timed park into one nobody
# wakes, and a stated time must never be cut down to its date (that would wake
# the card hours early).
_MARKER_TOKEN_RE = re.compile(r"SCHEDULED_UNTIL")
_MARKER_SEP_RE = re.compile(r"\s*[=:]\s*")
_MARKER_INSTANT_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}"                                # date
    r"(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:[.,]\d{1,6})?"     # optional time
    r"(?:Z|z|[+-]\d{2}:?\d{2})?)?"                      # optional offset
)
# What may follow the instant without changing it (``... - <why>``, quotes).
_MARKER_UNREAD_RE = re.compile(r"[.,:]?\d|:|[Tt]\d")
_MARKER_TAIL_PUNCT = ",;)]}>.\"'`"
_MARKER_LEAD_PUNCT = "`'\"([<{"


def parse_until_iso(text: str) -> Optional[int]:
    """ISO8601 instant -> epoch seconds. A naive stamp is read in the configured
    Hermes timezone (the zone workers see times in and cron schedules by), or
    server-local when none is set. ``None`` on any parse failure (callers
    decide whether that is an error)."""
    try:
        stamp = datetime.datetime.fromisoformat(text)
        if stamp.tzinfo is None and (zone := get_timezone()) is not None:
            stamp = stamp.replace(tzinfo=zone)
        return int(stamp.timestamp())
    except (ValueError, OverflowError, OSError):
        return None


def _marker_token(value: str) -> str:
    return re.split(r"[\s,;]", value.strip(), maxsplit=1)[0].strip("`'\"()[]<>")


def parse_scheduled_marker(text: Optional[str]) -> tuple[Optional[str], Optional[int]]:
    """``(raw, epoch)`` from a ``SCHEDULED_UNTIL=<ISO8601>`` marker in ``text``.

    ``(None, None)``: no marker. ``(raw, None)``: a marker that cannot be read
    with confidence (bad separator, unparseable instant, or a time that was
    stated but not read, e.g. ``2026-10-20 9:20``). Trailing prose is ignored;
    a date-only value means local midnight.
    """
    text = text or ""
    token = _MARKER_TOKEN_RE.search(text)
    if token is None:
        return None, None
    rest = text[token.end():]
    sep = _MARKER_SEP_RE.match(rest)
    if sep is None:
        return _marker_token(rest), None
    value = rest[sep.end():].lstrip(_MARKER_LEAD_PUNCT)
    instant = _MARKER_INSTANT_RE.match(value)
    if instant is None:
        return _marker_token(value), None
    tail = value[instant.end():]
    if tail and not tail[0].isspace() and tail[0] not in _MARKER_TAIL_PUNCT:
        return _marker_token(value), None
    after = tail.lstrip()
    # More instant after the match (``9:20`` after a date, ``T14:20``, a 7th
    # fraction digit) means it was not read in full; prose after it is fine.
    if _MARKER_UNREAD_RE.match(after):
        return _marker_token(value), None
    raw = instant.group(0)
    stamp = raw.replace(",", ".")
    return raw, parse_until_iso(stamp[:-1] + "+00:00" if stamp[-1] in "Zz" else stamp)


def resolve_deadline(reason: Optional[str], until: Optional[str]) -> Optional[int]:
    """Park deadline: explicit ``until`` beats a ``SCHEDULED_UNTIL=<ISO8601>``
    marker in ``reason``. A non-blank ``until`` or a marker that does not parse
    raises ``ValueError`` before any write, so a park the caller meant to be
    timed never silently becomes one only ``unblock`` can end."""
    until = (until or "").strip()
    if until:
        deadline = parse_until_iso(until)
        if deadline is None:
            raise ValueError(
                f"unparseable until {until!r}: expected ISO8601, e.g. 2026-10-14T09:30:00+03:00")
        return deadline
    raw, deadline = parse_scheduled_marker(reason)
    if raw is not None and deadline is None:
        raise ValueError(
            f"unreadable SCHEDULED_UNTIL marker {raw!r}: expected "
            "SCHEDULED_UNTIL=<ISO8601>, e.g. SCHEDULED_UNTIL=2026-10-14T09:30:00+03:00")
    return deadline


def backfill_scheduled_deadlines(conn: sqlite3.Connection) -> None:
    """Arm the timer of parks made before ``scheduled_until`` existed, from the
    marker in the reason of the event that parked them (the contract the
    ``kanban_schedule`` tool has always told workers to write). Run once, when
    the column is first added; unreadable markers stay event-parks."""
    rows = conn.execute(
        # rowid, not id: a drifted legacy board still has TEXT event ids here
        # (rebuilt later in the migration), where MAX(id) ranks e-9 over e-10.
        "SELECT t.id, e.payload FROM tasks t JOIN task_events e ON e.rowid = ("
        "  SELECT MAX(rowid) FROM task_events WHERE task_id = t.id AND kind = 'scheduled')"
        " WHERE t.status = 'scheduled' AND t.scheduled_until IS NULL"
    ).fetchall()
    for task_id, payload in rows:
        try:
            reason = (json.loads(payload or "{}") or {}).get("reason")
        except (ValueError, AttributeError):
            continue
        _raw, deadline = parse_scheduled_marker(reason if isinstance(reason, str) else None)
        if deadline is not None:
            conn.execute("UPDATE tasks SET scheduled_until = ? WHERE id = ?", (deadline, task_id))


def wake_due_scheduled(conn: sqlite3.Connection, now: int) -> int:
    """Re-gate every ``scheduled`` park whose deadline has passed; returns the
    count. Runs inside the caller's write txn (``recompute_ready``)."""
    from hermes_cli import kanban_db as _kb

    rows = conn.execute(
        "SELECT id, scheduled_until FROM tasks WHERE status = 'scheduled' "
        "AND scheduled_until <= ?", (now,),
    ).fetchall()
    for row in rows:
        task_id = row["id"]
        _kb._reclaim_dangling_run(
            conn, task_id, statuses=("scheduled",), now=now,
            note="invariant recovery on scheduled wake",
        )
        landing = _kb._landing_status_after_parents(conn, task_id)
        conn.execute(
            "UPDATE tasks SET status = ?, scheduled_until = NULL, current_run_id = NULL, "
            "consecutive_failures = 0, last_failure_error = NULL WHERE id = ?", (landing, task_id),
        )
        _kb._append_event(conn, task_id, "unblocked", {
            "reason": SCHEDULED_WAKE_REASON, "status": landing,
            "deadline": row["scheduled_until"],
        })
    return len(rows)


# Wait before the first automatic retry of a ``transient`` block; doubles per
# retry up to the max, so the default budget spans most of a working day.
TRANSIENT_RETRY_BASE_SECONDS = 15 * 60
TRANSIENT_RETRY_MAX_SECONDS = 4 * 3600


def _transient_retry_limit() -> int:
    from hermes_cli.kanban_db_dispatch import _kanban_config

    limit = _kanban_config().get("transient_retry_limit")
    return max(limit, 0) if type(limit) is int else DEFAULT_CONFIG["kanban"]["transient_retry_limit"]


def transient_parks(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Cards in ``blocked``/``triage`` because of a ``transient`` block; none when
    ``kanban.transient_retry_limit`` is 0. ``block_kind`` outlives the block, so the
    card's newest park/exit event must be that block, not a breaker trip or a move."""
    if _transient_retry_limit() == 0:
        return []
    return conn.execute(
        "SELECT t.id, t.status, t.block_recurrences, e.created_at FROM tasks t JOIN task_events e ON e.id = ("
        "  SELECT MAX(id) FROM task_events WHERE task_id = t.id AND kind IN"
        "  ('blocked', 'block_loop_detected', 'unblocked', 'gave_up', 'status', 'imported'))"
        " WHERE t.status IN ('blocked', 'triage') AND t.block_kind = 'transient'"
        " AND e.kind IN ('blocked', 'block_loop_detected')"
    ).fetchall()


def retry_due_transient(conn: sqlite3.Connection, now: int) -> int:
    """Send every ``transient`` park whose delay has passed back to work; returns the
    count. ``block_recurrences`` numbers the attempt, so the budget survives unblocks and
    only completion refills it. Runs inside the caller's write txn (``recompute_ready``)."""
    from hermes_cli import kanban_db as _kb

    limit, retried = _transient_retry_limit(), 0
    for row in transient_parks(conn):
        task_id, attempt = row["id"], max(int(row["block_recurrences"] or 0), 1)
        if attempt > limit:
            continue
        delay = min(TRANSIENT_RETRY_BASE_SECONDS * 2 ** (attempt - 1), TRANSIENT_RETRY_MAX_SECONDS)
        if now < row["created_at"] + delay:
            continue
        _kb._reclaim_dangling_run(
            conn, task_id, statuses=(row["status"],), now=now, note="invariant recovery on transient retry",
        )
        resume = _kb._resume_status_from_events(conn, task_id)
        landing = resume if _kb._parents_satisfied(conn, task_id) else "todo"
        conn.execute(
            "UPDATE tasks SET status = ?, current_run_id = NULL, "
            "consecutive_failures = 0, last_failure_error = NULL WHERE id = ?", (landing, task_id),
        )
        _kb._append_event(conn, task_id, "unblocked", {
            "reason": "transient retry", "status": landing, "resume_status": resume,
            "retry": attempt, "limit": limit,
        })
        retried += 1
    return retried


def schedule_task(
    conn: sqlite3.Connection, task_id: str, *, reason: Optional[str] = None,
    expected_run_id: Optional[int] = None, until: Optional[str] = None,
) -> bool:
    """Park in ``scheduled`` (waiting on time, not a human; not dispatchable).

    The deadline comes from ``until`` (ISO8601; beats the reason marker) or a
    ``SCHEDULED_UNTIL=<ISO8601>`` marker in ``reason``; with one, the dispatcher
    tick (``recompute_ready``) wakes the park once it passes. Without one,
    ``unblock_task`` is the only exit. Raises ``ValueError`` for a non-blank
    ``until`` or a ``SCHEDULED_UNTIL`` marker that does not parse, before any
    write, so the caller learns its park would have had no timer."""
    from hermes_cli import kanban_db as _kb

    deadline = resolve_deadline(reason, until)
    with _kb.write_txn(conn):
        params: list[Any] = [deadline, task_id]
        sql = """
            UPDATE tasks
               SET status       = 'scheduled',
                   claim_lock   = NULL,
                   claim_expires= NULL,
                   worker_pid   = NULL,
                   scheduled_until = ?
             WHERE id = ?
               AND status IN ('todo', 'ready', 'running', 'blocked')
        """
        if expected_run_id is not None:
            sql += " AND current_run_id = ?"
            params.append(int(expected_run_id))
        if conn.execute(sql, params).rowcount != 1:
            return False
        run_id = _kb._end_or_synthesize_run(
            conn, task_id, outcome="scheduled", status="scheduled", summary=reason, synthesize=bool(reason),
        )
        extra = {"scheduled_until": deadline} if deadline is not None else {}
        _kb._append_event(conn, task_id, "scheduled", {"reason": reason, **extra}, run_id=run_id)
        return True
