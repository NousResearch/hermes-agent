"""The ``scheduled`` park and its deadline timer: ``schedule_task`` resolves the
wake deadline at park time; the dispatcher tick (``recompute_ready``) wakes due
parks.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached
late-bound via ``_kb`` (import-cycle breaking).
"""

from __future__ import annotations

import datetime
import json
import re
import sqlite3
from typing import Any, Optional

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


_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _stamp_has_time(stamp_text: str) -> bool:
    # Date-only inputs carry no time-of-day ambiguity; every other written
    # form (lowercase t, basic 20261230T000000, hour-only T02) is a
    # time-bearing stamp. Decided on the text, not the parsed value:
    # midnight is a time-of-day exactly like 02:06.
    return not _DATE_ONLY_RE.match(stamp_text.strip())


def _require_offset_error(raw: str, what: str) -> ValueError:
    return ValueError(
        f"naive {what} {raw!r}: a time without an offset is ambiguous — a UTC "
        f"wall-clock read in the Hermes timezone lands 8h late. Add an offset, "
        f"e.g. {raw}-08:00 or {raw.replace(' ', 'T')}Z")


def _check_offset(stamp_text: str, what: str, *, require_offset: bool) -> None:
    """Refuse a time-bearing stamp with no offset when ``require_offset``.

    Date-only stamps carry no time-of-day ambiguity and stay allowed. The
    agent/CLI schedule paths require an offset; kernel callers (backfill,
    legacy tests) keep the naive-as-Hermes-tz reading.
    """
    if not require_offset:
        return
    try:
        parsed = datetime.datetime.fromisoformat(stamp_text)
    except ValueError:
        return  # parse errors are reported by the caller
    if parsed.tzinfo is None and _stamp_has_time(stamp_text):
        raise _require_offset_error(stamp_text, what)


def format_deadline(epoch: int) -> str:
    """Epoch -> ISO8601 in the configured Hermes timezone (server-local when
    unset), so a worker/operator sees the deadline in the zone they reasoned
    in — not a bare epoch that hides an 8h misread."""
    zone = get_timezone()
    if zone is not None:
        try:
            return datetime.datetime.fromtimestamp(epoch, tz=zone).isoformat()
        except (ValueError, OSError, OverflowError):
            pass
    # Native local conversion handles DST; a fixed-offset tzinfo captured
    # from "now" would misstate deadlines across a transition.
    try:
        return datetime.datetime.fromtimestamp(epoch).astimezone().isoformat()
    except (ValueError, OSError, OverflowError):
        return datetime.datetime.fromtimestamp(epoch, tz=datetime.UTC).isoformat()


# --- Reason-stated time vs stored deadline (drift guard) --------------------

_ZONE_ALIASES = {
    "PT": "America/Los_Angeles", "LA": "America/Los_Angeles",
    "ET": "America/New_York", "NYC": "America/New_York",
    "UTC": "UTC", "GMT": "UTC", "Z": "UTC",
}
# Abbreviations that name a fixed offset, not a zone: PST must stay UTC-8
# (and PDT UTC-7) on ambiguous local dates instead of folding to fold=0.
_FIXED_OFFSET_ALIASES = {
    "PST": datetime.timedelta(hours=-8), "PDT": datetime.timedelta(hours=-7),
    "EST": datetime.timedelta(hours=-5), "EDT": datetime.timedelta(hours=-4),
}
# Optional explicit date (``2026-12-29T18:06:00Z``), then a time-of-day with
# a zone: ``18:06 PT``, ``18:06-08:00``, ``02:06 UTC``, ``18:06 UTC+02:00``,
# ``at 17:30 PST``. A bare ``18:06`` is deliberately not matched: without a
# stated zone there is nothing to drift from.
_REASON_TIME_RE = re.compile(
    r"(?:(?P<date>\d{4}-\d{2}-\d{2})[T ])?"
    r"(?P<hh>\d{1,2}):(?P<mm>\d{2})(?::(?P<ss>\d{2}))?"
    r"\s*(?:(?P<zone>PT|PST|PDT|ET|EST|EDT|UTC|GMT|LA|NYC|Z)\b"
    r"(?P<zoff>[+-]\d{2}:?\d{2})?|(?P<off>[+-]\d{2}:?\d{2}))?",
    re.IGNORECASE)
_SCHEDULE_DRIFT_TOLERANCE_SECONDS = 30 * 60


def _offset_tz(off: str):
    sign = 1 if off[0] == "+" else -1
    digits = off[1:].replace(":", "")
    try:
        return datetime.timezone(sign * datetime.timedelta(
            hours=int(digits[:2]), minutes=int(digits[2:] or "0")))
    except (ValueError, OverflowError):
        return None


def _reason_time_candidates(match: re.Match, deadline: int) -> list[int]:
    """Epoch candidates for a reason-stated time. An explicit date is used
    as written; otherwise the time-of-day is tried on the deadline's local
    date +/- 1 day (the stated day may differ by the very offset error being
    checked). Zoneinfo candidates try both folds, so an ambiguous local
    time (DST fall-back) matches either interpretation."""
    hh, mm = int(match.group("hh")), int(match.group("mm"))
    if hh > 23 or mm > 59:
        return []
    ss = int(match.group("ss") or 0)
    if ss > 59:
        return []
    off = match.group("zoff") or match.group("off")
    zone_name = (match.group("zone") or "").upper()
    tz = _offset_tz(off) if off else None
    if tz is None and zone_name in _FIXED_OFFSET_ALIASES:
        tz = datetime.timezone(_FIXED_OFFSET_ALIASES[zone_name])
    if tz is None and zone_name in _ZONE_ALIASES:
        try:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo(_ZONE_ALIASES[zone_name])
        except Exception:
            return []
    if tz is None:
        return []  # bare time-of-day: no zone stated
    if match.group("date"):
        try:
            day = datetime.date.fromisoformat(match.group("date"))
        except ValueError:
            return []
        days = [day]
    else:
        anchor = datetime.datetime.fromtimestamp(deadline, tz=tz)
        days = [anchor.date() + datetime.timedelta(days=d) for d in (-1, 0, 1)]
    out = []
    for day in days:
        for fold in (0, 1):
            try:
                epoch = int(datetime.datetime(
                    day.year, day.month, day.day, hh, mm, ss,
                    tzinfo=tz, fold=fold).timestamp())
            except (ValueError, OverflowError, OSError):
                continue
            if epoch not in out:
                out.append(epoch)
    return out


def check_reason_time_drift(reason: Optional[str], deadline: int, *,
                            tolerance: int = _SCHEDULE_DRIFT_TOLERANCE_SECONDS) -> list[dict]:
    """Flag every explicit zone-qualified time stated in ``reason`` whose
    closest candidate instant disagrees with ``deadline`` by > ``tolerance``.
    One entry per distinct stated time; empty when nothing is stated or all
    stated times agree (within tolerance)."""
    if not reason or deadline is None:
        return []
    hits: list[dict] = []
    seen: set[tuple[str, ...]] = set()
    for match in _REASON_TIME_RE.finditer(reason):
        stated = f"{match.group('hh')}:{match.group('mm')}"
        # Dedupe on time (incl. seconds) + zone spec, not time alone: "18:06
        # PT" and "18:06 UTC" share an hh:mm but are different instants, so
        # each spec must be checked (a drift in one must not hide the other).
        spec = (match.group("zoff") or match.group("off") or "").replace(":", "").upper() or \
            (match.group("zone") or "").upper()
        key = (stated, match.group("ss") or "", spec, match.group("date") or "")
        if key in seen:
            continue
        candidates = _reason_time_candidates(match, deadline)
        if not candidates:
            continue
        seen.add(key)
        closest = min(candidates, key=lambda c: abs(c - deadline))
        drift = abs(closest - deadline)
        if drift > tolerance:
            hits.append({"stated": stated, "stated_epoch": closest,
                         "scheduled_until": deadline, "drift_seconds": drift})
    return hits


def scheduled_drift_report(conn: sqlite3.Connection, *,
                           tolerance: int = _SCHEDULE_DRIFT_TOLERANCE_SECONDS) -> list[dict]:
    """Every ``scheduled`` park whose stored deadline disagrees with a
    zone-qualified time stated in its latest ``scheduled`` event reason by
    more than ``tolerance`` — the fleet-supervisor view of the +8h misread."""
    rows = conn.execute(
        "SELECT t.id, t.scheduled_until FROM tasks t "
        "WHERE t.status = 'scheduled' AND t.scheduled_until IS NOT NULL").fetchall()
    report: list[dict] = []
    for row in rows:
        task_id, deadline = row["id"], row["scheduled_until"]
        ev = conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'scheduled' "
            "ORDER BY rowid DESC LIMIT 1", (task_id,)).fetchone()
        if ev is None:
            continue
        try:
            reason = (json.loads(ev["payload"] or "{}") or {}).get("reason")
        except (ValueError, AttributeError):
            continue
        for hit in check_reason_time_drift(reason if isinstance(reason, str) else None,
                                           deadline, tolerance=tolerance):
            report.append({"task_id": task_id, **hit})
    return report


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


def resolve_deadline(reason: Optional[str], until: Optional[str], *,
                     require_offset: bool = False) -> Optional[int]:
    """Park deadline: explicit ``until`` beats a ``SCHEDULED_UNTIL=<ISO8601>``
    marker in ``reason``. A non-blank ``until`` or a marker that does not parse
    raises ``ValueError`` before any write, so a park the caller meant to be
    timed never silently becomes one only ``unblock`` can end. With
    ``require_offset`` a time-bearing stamp without an offset is also refused:
    naive stamps are read in the Hermes timezone, so a UTC wall-clock with
    the Z dropped lands one zone-offset late (t_e5791789)."""
    until = (until or "").strip()
    if until:
        _check_offset(until, "until", require_offset=require_offset)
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
    if raw is not None and require_offset:
        _check_offset(raw, "SCHEDULED_UNTIL marker", require_offset=True)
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
        landing = "triage" if _kb.is_loop_parked(conn, task_id) else _kb._landing_status_after_parents(conn, task_id)
        conn.execute(
            "UPDATE tasks SET status = ?, scheduled_until = NULL, current_run_id = NULL, "
            "consecutive_failures = 0, last_failure_error = NULL WHERE id = ?", (landing, task_id),
        )
        _kb._append_event(conn, task_id, "unblocked", {
            "reason": SCHEDULED_WAKE_REASON, "status": landing,
            "deadline": row["scheduled_until"], "automatic": True,
        })
    return len(rows)


def schedule_task(
    conn: sqlite3.Connection, task_id: str, *, reason: Optional[str] = None,
    expected_run_id: Optional[int] = None, until: Optional[str] = None,
    require_offset: bool = False,
) -> bool:
    """Park in ``scheduled`` (waiting on time, not a human; not dispatchable).

    The deadline comes from ``until`` (ISO8601; beats the reason marker) or a
    ``SCHEDULED_UNTIL=<ISO8601>`` marker in ``reason``; with one, the dispatcher
    tick (``recompute_ready``) wakes the park once it passes. Without one,
    ``unblock_task`` is the only exit. Raises ``ValueError`` for a non-blank
    ``until`` or a ``SCHEDULED_UNTIL`` marker that does not parse, before any
    write, so the caller learns its park would have had no timer."""
    from hermes_cli import kanban_db as _kb

    deadline = resolve_deadline(reason, until, require_offset=require_offset)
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
