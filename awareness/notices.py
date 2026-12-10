"""Broken watchers reach the user once, through the cron incidents throttle.

A watcher job delivers locally (a tick that worked has nothing to say), so the incident its failing
run records would sit at ``detected`` with nobody told. The awareness tick reads those incidents and
turns each one that is due into ONE notice line in its own output: due = never told (``detected``) or
told longer ago than ``cron.failure_repeat_alert_hours`` (the reminder the scheduler gives every other
job). Marking the incident ``alerted`` once the notice went out restarts that cooldown; a good watcher
tick resolves it, and the user's ``hermes cron incidents ack`` closes it for good.
"""

from __future__ import annotations

from dataclasses import dataclass

from cron.builtin_jobs import builtin_script

__all__ = ["WatcherIncident", "due_watcher_notices", "mark_told", "notice_headline", "notice_text",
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


def mark_told(incidents: list[WatcherIncident]) -> None:
    from cron.incidents import set_incident_state

    for incident in incidents:
        set_incident_state(incident.incident_id, "alerted")
