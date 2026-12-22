"""Broken watchers reach the user once, through the cron incidents throttle.

A watcher job delivers locally (a tick that worked has nothing to say), so the incident its failing
run records would sit at ``detected`` with nobody told. The awareness tick reads those incidents and
turns each one that is due into ONE notice line in its own output: due = never told (``detected``) or
told longer ago than ``cron.failure_repeat_alert_hours`` (the reminder the scheduler gives every other
job). Marking the incident ``alerted`` once the notice went out restarts that cooldown; a good watcher
tick resolves it, and the user's ``hermes cron incidents ack`` closes it for good.

A watcher whose cursor is older than the provider keeps changes restarts from a recent bound: no
failure, so no incident; the span it could not read (``CoverageGap``) is told by the next tick, once.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime

from awareness.queue import coverage_gap_key, read_state, record_event_in, state_keys, transaction
from cron.builtin_jobs import builtin_script
from hermes_time import now as _hermes_now

__all__ = ["CoverageGap", "WatcherIncident", "acknowledge_in", "clear_coverage_gaps", "due_coverage_gaps",
           "due_watcher_notices", "gap_notice_headline", "gap_notice_text", "notice_headline", "notice_text",
           "open_watcher_incidents"]


@dataclass(frozen=True)
class WatcherIncident:
    incident_id: str
    account: str
    error: str
    state: str


def _watcher_accounts(*, failing_only: bool = False) -> dict[str, str]:
    """job id -> watched account, for every watcher job of this profile (``failing_only``: whose latest
    run failed; a watcher that recovered has nothing left to tell)."""
    from awareness.watch_jobs import WATCH_RUNNER
    from cron.jobs import list_jobs

    prefix = builtin_script(WATCH_RUNNER, "")
    return {str(job["id"]): str(job["script"])[len(prefix):]
            for job in list_jobs(include_disabled=True) if str(job.get("script") or "").startswith(prefix)
            and not (failing_only and job.get("last_status") == "ok")}


def open_watcher_incidents() -> list[WatcherIncident]:
    """Open incidents of watchers that are still failing."""
    from cron.incidents import list_incidents

    accounts = _watcher_accounts(failing_only=True)
    return [WatcherIncident(incident_id=row["id"], account=accounts[row["job_id"]], error=str(row["error"] or ""),
                            state=row["state"])
            for state in ("detected", "alerted") for row in list_incidents(state) if row["job_id"] in accounts]


def due_watcher_notices() -> list[WatcherIncident]:
    from cron.incidents import get_incident
    from cron.scheduler import _repeat_alert_withheld

    due = []
    for incident in open_watcher_incidents():
        row = get_incident(incident.incident_id) or {}
        if incident.state == "detected" or not _repeat_alert_withheld(row):
            due.append(incident)
    return due


def notice_text(incidents: list[WatcherIncident]) -> str:
    lines = [f"- {incident.error}" for incident in incidents]
    return ("Hermes could not check some of the accounts it watches:\n" + "\n".join(lines)
            + "\nFix the cause (for an expired sign-in: `hermes connectors connect <app> --reconnect`); "
              "the next good check clears this. Details: `hermes cron incidents`.")


def notice_headline(incidents: list[WatcherIncident]) -> str:
    """The notice's Inbox headline: which account (or how many) Hermes could not check."""
    from awareness.consent import account_labels

    labels = account_labels()
    names = sorted({labels.get(i.account, i.account) for i in incidents})
    return f"Hermes can't check {names[0]}" if len(names) == 1 else f"Hermes can't check {len(names)} accounts"


@dataclass(frozen=True)
class CoverageGap:
    """A span a watcher could no longer read (``queue.note_coverage_gap``): its cursor was older than
    the provider keeps changes, so it restarted from a recent bound. Not a failure (the watcher reads
    on), so no incident: the next awareness tick tells the user once, then forgets it."""

    account: str
    since: str
    until: str
    raw: str  # the stored value, so clearing never drops a gap widened after it was read


def due_coverage_gaps() -> list[CoverageGap]:
    prefix = coverage_gap_key("")
    gaps = []
    for key in state_keys(prefix):
        row = read_state(key)
        if row is None:
            continue
        try:
            value = json.loads(row[0])
        except ValueError:
            continue
        if isinstance(value, dict) and isinstance(value.get("since"), str) and isinstance(value.get("until"), str):
            gaps.append(CoverageGap(account=key[len(prefix):], since=value["since"], until=value["until"],
                                    raw=row[0]))
    return gaps


def _when(stamp: str) -> str:
    try:
        parsed = datetime.fromisoformat(stamp)
    except ValueError:
        return stamp
    parsed = parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return parsed.astimezone(_hermes_now().tzinfo).strftime("%Y-%m-%d %H:%M")


def gap_notice_text(gaps: list[CoverageGap]) -> str:
    from awareness.consent import account_labels

    labels = account_labels()
    lines = [f"- {labels.get(g.account, g.account)}: changes made between {_when(g.since)} and {_when(g.until)}"
             for g in gaps]
    return ("Hermes could not look far enough back in some of the accounts it watches (the provider no longer "
            "keeps changes from that long ago), so changes in these spans may have been missed:\n"
            + "\n".join(lines) + "\nIt is watching them again from the later time; check them yourself if it matters.")


def gap_notice_headline(gaps: list[CoverageGap]) -> str:
    from awareness.consent import account_labels

    labels = account_labels()
    names = sorted({labels.get(g.account, g.account) for g in gaps})
    return (f"Hermes may have missed changes in {names[0]}" if len(names) == 1
            else f"Hermes may have missed changes in {len(names)} accounts")


def clear_coverage_gaps(gaps: list[CoverageGap]) -> None:
    """Forget the told gaps; one widened since it was read stays to be told."""
    with transaction() as conn:
        _clear_gaps_in(conn, gaps)


def _clear_gaps_in(conn, gaps: list[CoverageGap]) -> None:
    for gap in gaps:
        conn.execute("DELETE FROM awareness_state WHERE key = ? AND value = ?", (coverage_gap_key(gap.account), gap.raw))


def acknowledge_in(conn, incidents: list[WatcherIncident], gaps: list[CoverageGap]) -> None:
    """Inside the transaction that keeps the notices for delivery (``awareness.queue.transaction()``): the
    told gaps are forgotten and the told incidents marked ``alerted`` (restarting their cooldown, as
    ``cron.incidents.set_incident_state`` does; a closed one stays closed), so a notice that is kept is
    never composed again, and one that was not kept is still due. The incidents table lives in the same
    database (``cron/executions.db``), so this is one commit with the kept post."""
    _clear_gaps_in(conn, gaps)
    for gap in gaps:
        record_event_in(conn, "notice", account=gap.account, ref=f"coverage_gap:{gap.since}")
    if incidents and conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'cron_incidents'").fetchone():
        at = _hermes_now().isoformat()
        conn.executemany("UPDATE cron_incidents SET state = 'alerted', alerted_at = ? WHERE id = ? AND state IN ('detected', 'alerted')",
                         [(at, incident.incident_id) for incident in incidents])
    for incident in incidents:
        record_event_in(conn, "notice", account=incident.account, ref=incident.incident_id)
