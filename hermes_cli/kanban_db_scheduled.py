"""Scheduled-card parking and the ``SCHEDULED_UNTIL`` wake-up sweep.

Split out of ``hermes_cli.kanban_db`` (which lists this module's public names in
its tail import block). ``kanban_schedule`` documents a
``SCHEDULED_UNTIL=<ISO8601>`` marker in the park ``reason`` as the wake-up
contract; nothing read it, so a marker-parked card was immortal and its children
stalled behind it while the board reported healthy. This module owns the whole
cycle: ``schedule_task`` writes the park, ``parse_scheduled_marker`` /
``scheduled_park`` read the marker, and ``promote_due_scheduled`` is the
dispatcher sweep that wakes a due card.

Origin-resident helpers are reached late-bound via ``_kb`` (import-cycle
breaking), imported LAST so ``kanban_db`` is fully populated before it imports
from here.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


def schedule_task(
    conn: sqlite3.Connection, task_id: str, *, reason: Optional[str] = None,
    expected_run_id: Optional[int] = None,
) -> bool:
    """Park in ``scheduled`` (waiting on time, not a human; not dispatchable)
    until ``unblock_task`` re-gates it."""
    with _kb.write_txn(conn):
        params: list[Any] = [task_id]
        sql = """
            UPDATE tasks
               SET status       = 'scheduled',
                   claim_lock   = NULL,
                   claim_expires= NULL,
                   worker_pid   = NULL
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
        _kb._append_event(conn, task_id, "scheduled", {"reason": reason}, run_id=run_id)
        return True


# ``kanban_schedule`` documents a wake-up marker in ``reason``; this is the only
# reader of it (t_ddceaa65). Absent marker = human park (explicit unblock only);
# present-but-unreadable = fail loud, never silently trust it.
#
# Near-miss spellings are the dangerous case, so the grammar is explicit rather
# than permissive (review round 1 on t_ddceaa65):
#   * the token must be followed by ``=`` or ``:``; ``SCHEDULED_UNTIL 2026-..``
#     (whitespace separator) is INVALID, not "no marker" — a missing marker
#     would silently turn a timed park into a human park that nobody wakes;
#   * the value must start with a full ISO-8601 instant, optionally with a
#     space-separated time (``2026-10-20 14:20``). A *time* is never truncated
#     away: a value whose time cannot be read is INVALID, so a card can never
#     wake hours early on the date alone.
_SCHEDULED_MARKER_TOKEN_RE = re.compile(r"scheduled_until", re.IGNORECASE)
_SCHEDULED_MARKER_SEP_RE = re.compile(r"\s*[=:]\s*")
_SCHEDULED_INSTANT_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}"                                   # date
    r"(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d{1,6})?"         # optional time
    r"(?:Z|z|[+-]\d{2}:?\d{2})?)?"                         # optional offset
)
# Characters that may sit between the instant and trailing prose without
# making the value a different deadline (the fleet writes ``- <why>``).
_SCHEDULED_TAIL_PUNCT = ",;)]}>.\"'`"
_SCHEDULED_LEAD_PUNCT = "`'\"([<{"


# A marker this far past its instant is STALE: the window it was waiting for has
# closed, so firing the card late would run it against a world that moved on
# (t_cc7e5589 missed its 02:00Z window). A stale marker is reported by every
# surface and never promoted.
SCHEDULED_MARKER_STALE_AFTER_SECONDS = 24 * 60 * 60


def _unreadable_marker_token(value: str) -> str:
    """The token to report for a marker that cannot be read (always non-None)."""
    token = (value or "").strip()
    if not token:
        return ""
    token = re.split(r"[\s,;]", token, maxsplit=1)[0]
    return token.strip("`'\"()[]<>")


def parse_scheduled_marker(reason: Optional[str]) -> tuple[Optional[str], Optional[int]]:
    """``(raw_token, epoch_seconds)`` from a ``SCHEDULED_UNTIL=<ISO8601>`` marker.

    ``(None, None)``: no marker — a plain park waiting for ``unblock``.
    ``(raw, None)``: a ``SCHEDULED_UNTIL`` token that cannot be read with
    confidence; the caller must fail loud (``scheduled_marker_invalid``)
    instead of trusting an unparseable — or silently reinterpreted — deadline.
    Trailing prose after the token (the fleet writes ``"- <why>"``) is ignored.
    A date-only value means local midnight; a value that carries a time is
    never reduced to its date.
    """
    if not reason:
        return None, None
    text = str(reason)
    token_match = _SCHEDULED_MARKER_TOKEN_RE.search(text)
    if token_match is None:
        return None, None
    rest = text[token_match.end():]
    separator = _SCHEDULED_MARKER_SEP_RE.match(rest)
    if separator is None:
        # ``SCHEDULED_UNTIL 2026-10-20T14:20:00+01:00`` — a marker the author
        # meant, with a spelling this reader does not accept. Loud, never
        # "no marker": silence here is the bug this whole card is about.
        return _unreadable_marker_token(rest), None
    value = rest[separator.end():]
    lead = len(value) - len(value.lstrip(_SCHEDULED_LEAD_PUNCT))
    value = value[lead:]
    instant = _SCHEDULED_INSTANT_RE.match(value)
    if instant is None:
        return _unreadable_marker_token(value), None
    raw = instant.group(0)
    tail = value[instant.end():]
    if tail and not tail[0].isspace() and tail[0] not in _SCHEDULED_TAIL_PUNCT:
        # ``2026-10-20T14`` / ``2026-10-20_why``: the instant is glued to
        # something this reader would have to guess at.
        return _unreadable_marker_token(value), None
    remainder = tail.lstrip()
    if remainder[:1].isdigit() or remainder[:1] in (":", "T", "t"):
        # ``2026-10-20 14`` / ``2026-10-20 9:20``: a time was stated but not
        # read — never promote this at 00:00 on the date.
        return _unreadable_marker_token(value), None
    if not raw:
        return "", None
    iso = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        from datetime import datetime
        due = datetime.fromisoformat(iso)
    except (ValueError, TypeError):
        return raw, None
    if due.tzinfo is None:
        due = due.replace(tzinfo=datetime.now().astimezone().tzinfo)
    try:
        return raw, int(due.timestamp())
    except (OverflowError, OSError, ValueError):
        return raw, None


def scheduled_marker_reason(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """``reason`` of the ``scheduled`` event that produced the current park."""
    event = _kb._latest_event(conn, task_id, "scheduled")
    return _kb._json_dict(_kb._row_get(event, "payload")).get("reason")


def scheduled_park(
    conn: sqlite3.Connection, task_id: str, *, now: Optional[int] = None,
) -> dict[str, Any]:
    """Read-only view of a ``scheduled`` card's wake-up marker.

    ``state``: ``no_marker`` (human park), ``invalid`` (marker unreadable),
    ``body_marker`` (marker written in the card body, where no sweep looks),
    ``pending`` (marker in the future), ``due`` (marker elapsed — the
    dispatcher promotes it on its next pass), ``stale`` (marker elapsed by more
    than ``SCHEDULED_MARKER_STALE_AFTER_SECONDS`` — reported, never promoted).
    """
    reason = scheduled_marker_reason(conn, task_id)
    raw, due = parse_scheduled_marker(reason)
    source = "reason"
    if raw is None:
        # A marker in the card BODY is not a park instruction: nothing reads it,
        # so trusting it would recreate the silent-permanent-park bug. Report it
        # loudly instead of guessing at the intent.
        body_row = conn.execute("SELECT body FROM tasks WHERE id = ?", (task_id,)).fetchone()
        body_raw, _body_due = parse_scheduled_marker(_kb._row_get(body_row, "body"))
        if body_raw is not None:
            raw, due, source = body_raw, None, "body"
    now = int(now if now is not None else time.time())
    if raw is None:
        state = "no_marker"
    elif due is None:
        state = "body_marker" if source == "body" else "invalid"
    elif due <= now:
        # Past its instant by more than the staleness window: promoting it now
        # would fire a window that closed long ago. Stay parked, report loudly.
        state = "stale" if (now - due) > SCHEDULED_MARKER_STALE_AFTER_SECONDS else "due"
    else:
        state = "pending"
    return {
        "marker": raw,
        "due_at": due,
        "state": state,
        "source": source,
        "overdue_seconds": (now - due) if due is not None and due <= now else None,
    }


def scheduled_overdue_rows(
    conn: sqlite3.Connection, *, now: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Every parked card whose marker carries a verdict, for the stats surface.

    ``due`` rows exist only until the next dispatcher pass promotes them, so a
    non-empty list means either the tick is not running or the marker itself
    cannot be trusted. ``scheduled`` is not a stalled state, so without this a
    permanently parked card leaves the board looking healthy.
    """
    now = int(now if now is not None else time.time())
    overdue: list[dict[str, Any]] = []
    for row in conn.execute("SELECT id FROM tasks WHERE status = 'scheduled' ORDER BY id"):
        park = scheduled_park(conn, row["id"], now=now)
        if park["state"] in ("due", "invalid", "body_marker", "stale"):
            overdue.append({"id": row["id"], **park})
    return overdue


@dataclass(frozen=True)
class ScheduledSweep:
    """Outcome of one ``promote_due_scheduled`` pass."""

    promoted: list[str] = field(default_factory=list)
    """Woken ids; each carries a ``scheduled_marker_passed`` event."""
    invalid_marker: list[str] = field(default_factory=list)
    """Ids left parked because their marker could not be read."""
    stale_marker: list[str] = field(default_factory=list)
    """Ids left parked because their marker closed past the staleness window."""


def promote_due_scheduled(
    conn: sqlite3.Connection, *, now: Optional[int] = None,
) -> ScheduledSweep:
    """Wake ``scheduled`` cards whose ``SCHEDULED_UNTIL`` marker has elapsed.

    The documented contract was that a board sweep unblocks a parked card once
    its marker passes, but no code read the marker: a parked card was immortal
    and its children stalled behind it with the board reporting healthy
    (t_ddceaa65). This is that sweep, run on every dispatcher pass:

    * marker elapsed -> land on the card's resumable phase with the parents
      re-gated (``ready``, or ``todo`` when a parent is still open — the same
      landing ``unblock_task`` computes) and append ``scheduled_marker_passed``;
    * marker unreadable -> stay parked, append ``scheduled_marker_invalid`` once
      per distinct marker so the estate reports it;
    * marker STALE (elapsed by more than ``SCHEDULED_MARKER_STALE_AFTER_SECONDS``)
      -> stay parked and append ``scheduled_marker_stale`` once per distinct
      marker: a window that closed long ago must never be fired late, so this is
      a human decision (re-park deliberately, or unblock);
    * marker only in the card BODY -> same loud path: no sweep reads the body,
      so trusting it would rebuild the silent-permanent-park bug;
    * no marker -> untouched: ``scheduled`` without a marker stays a
      human-parked state woken only by ``unblock_task``;
    * ``blocked``/``needs_input`` are never inspected here — a different state
      with different (sticky) semantics.

    ``consecutive_failures`` is deliberately NOT reset (unlike a deliberate
    operator unblock): an automatic wake is not a success signal, so the
    breaker still accumulates across cycles.
    """
    now = int(now if now is not None else time.time())
    rows = conn.execute("SELECT id FROM tasks WHERE status = 'scheduled' ORDER BY id").fetchall()
    promoted: list[str] = []
    invalid: list[str] = []
    stale: list[str] = []
    if not rows:
        return ScheduledSweep()
    with _kb.write_txn(conn):
        for row in rows:
            task_id = row["id"]
            if _kb._task_status(conn, task_id) != "scheduled":
                continue
            park = scheduled_park(conn, task_id, now=now)
            raw = park["marker"]
            if park["state"] == "no_marker":
                continue
            if park["state"] in ("invalid", "body_marker"):
                invalid.append(task_id)
                last = _kb._json_dict(_kb._row_get(
                    _kb._latest_event(conn, task_id, "scheduled_marker_invalid"), "payload",
                ))
                if (last.get("marker"), last.get("source")) != (raw, park["source"]):
                    _kb._append_event(
                        conn, task_id, "scheduled_marker_invalid",
                        {"marker": raw, "source": park["source"]},
                    )
                continue
            if park["state"] == "stale":
                # Elapsed past the staleness window: the window it waited for is
                # gone, so it is NOT promoted. Report it once per distinct marker
                # (a human re-parks or unblocks deliberately).
                stale.append(task_id)
                last = _kb._json_dict(_kb._row_get(
                    _kb._latest_event(conn, task_id, "scheduled_marker_stale"), "payload",
                ))
                if (last.get("marker"), last.get("due_at")) != (raw, park["due_at"]):
                    _kb._append_event(
                        conn, task_id, "scheduled_marker_stale",
                        {"marker": raw, "due_at": park["due_at"],
                         "overdue_seconds": park["overdue_seconds"]},
                    )
                continue
            if park["state"] != "due":
                continue
            new_status = _kb._landing_status_after_parents(conn, task_id)
            # Invariant ``current_run_id IS NULL <=> run row terminal``; a parked
            # card normally has no open run, so this is a no-op safety net.
            _kb._reclaim_dangling_run(
                conn, task_id, statuses=("scheduled",), now=now,
                note="invariant recovery on scheduled marker",
            )
            cur = conn.execute(
                "UPDATE tasks SET status = ?, current_run_id = NULL "
                "WHERE id = ? AND status = 'scheduled'", (new_status, task_id),
            )
            if cur.rowcount != 1:
                continue
            _kb._append_event(
                conn, task_id, "scheduled_marker_passed",
                {"marker": raw, "due_at": park["due_at"], "status": new_status},
            )
            promoted.append(task_id)
    return ScheduledSweep(promoted, invalid, stale)


# Late-bound origin namespace (see module docstring); imported LAST so
# ``kanban_db`` is fully populated before it imports from here.
from hermes_cli import kanban_db as _kb
