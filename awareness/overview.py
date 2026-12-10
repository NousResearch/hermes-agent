"""One read of everything a settings page shows about watching: the ``hermes awareness status``
numbers (:func:`awareness.status.status_report`), the ``awareness:`` settings, and per watched account
its watcher job's last check and any broken-watcher notice still open.

The Desktop's ``awareness.status`` RPC answers from here, so it shows the same counts as the CLI.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

__all__ = ["AccountOverview", "AwarenessOverview", "PersonOverview", "awareness_overview"]


@dataclass(frozen=True)
class AccountOverview:
    key: str
    label: str
    app: Optional[str]
    mcp_server: Optional[str]
    connection_id: Optional[str]
    seen: int
    queued: int
    triage_calls: int
    triaged: int
    wakes: int
    cap_holds: int
    cost_usd: float
    last_check_at: Optional[str]
    last_status: Optional[str]
    # The last read that worked; differs from ``last_check_at`` when the latest check failed.
    last_ok_at: Optional[str]
    paused: bool
    broken: Optional[str]


@dataclass(frozen=True)
class PersonOverview:
    name: str
    reason: str  # English, as `hermes awareness status` says it
    reasons: tuple[str, ...]  # awareness.people.REASON_TEXT codes, for a translated line
    sent: int


@dataclass(frozen=True)
class AwarenessOverview:
    accounts: tuple[AccountOverview, ...]
    watchable_apps: tuple[str, ...]
    wakes_today: int
    held_by_cap_today: int  # the daily limit's holds today; 0 = it has not been reached
    triage_calls: int
    triaged_today: int
    total_cost_usd: float
    cost_today_usd: float
    waiting: int
    in_digest: int
    quiet_start: str
    quiet_end: str
    in_quiet_hours: bool
    digest_at: str
    next_digest_at: Optional[str]
    quiet_label: str = ""  # "11pm-7am (from when you're usually active)"
    quiet_source: str = ""  # config | activity | default
    digest_label: str = ""  # "6:30am (shortly after your day usually starts)"
    digest_source: str = ""  # config | activity | default: where digest_at came from
    triage_model: str = ""  # the model the last triage call ran on
    people: tuple[PersonOverview, ...] = ()  # read-only: who Hermes treats as important, and why


def _digest_job() -> Optional[dict[str, Any]]:
    from awareness.pipeline import DIGEST_RUNNER
    from cron.builtin_jobs import builtin_script
    from cron.jobs import list_jobs

    script = builtin_script(DIGEST_RUNNER, "")
    return next((job for job in list_jobs(include_disabled=True) if job.get("script") == script), None)


def _next_digest(job: dict[str, Any], schedule: str) -> Optional[str]:
    """When the digest next goes out at the time in force (``AwarenessSettings.digest_schedule``, what
    the scheduler moves the job to on its next tick), never the job's slot before a learned time moved it."""
    from cron.jobs import compute_next_run, parse_schedule

    if not job:
        return None
    if (job.get("schedule") or {}).get("expr") == schedule:
        return job.get("next_run_at")
    return compute_next_run(parse_schedule(schedule, timezone=job), timezone=job)


def _account(account, row, broken: dict[str, str], worked: dict[str, str]) -> AccountOverview:
    from awareness.watch_jobs import watcher_job

    job = watcher_job(account) or {}
    return AccountOverview(
        key=account.key, label=account.label, app=account.app, mcp_server=account.mcp_server,
        connection_id=account.connection_id, seen=row.seen if row else 0, queued=row.queued if row else 0,
        triage_calls=len(row.triage_calls) if row else 0, triaged=row.triaged if row else 0, wakes=len(row.wakes) if row else 0,
        cap_holds=row.cap_holds if row else 0, cost_usd=row.cost_usd if row else 0.0,
        last_check_at=job.get("last_run_at"), last_status=job.get("last_status"),
        last_ok_at=worked.get(account.key),
        paused=bool(job) and job.get("state") == "paused", broken=broken.get(account.key))


def awareness_overview(*, now: Optional[datetime] = None) -> AwarenessOverview:
    from awareness import queue
    from awareness.consent import watched_accounts
    from awareness.notices import open_watcher_incidents
    from awareness.settings import awareness_settings
    from awareness.status import status_report
    from awareness.watchers import DEFINITIONS
    from hermes_time import now as _hermes_now

    now = now or _hermes_now()
    report = status_report(now=now)
    settings = awareness_settings()
    rows = {row.account: row for row in report.accounts}
    # A watcher job names its account by key; the notice text is the failed run's own error.
    broken: dict[str, str] = {}
    for incident in open_watcher_incidents():
        broken.setdefault(incident.account, incident.error)
    accounts = watched_accounts()
    worked = queue.last_event_at("tick")
    digest = _digest_job() or {}
    return AwarenessOverview(
        accounts=tuple(_account(a, rows.get(a.key), broken, worked) for a in accounts),
        watchable_apps=tuple(sorted(DEFINITIONS)),
        wakes_today=report.wakes_today, held_by_cap_today=report.held_by_cap_today,
        triage_calls=report.triage_calls, triaged_today=report.triaged_today,
        total_cost_usd=report.total_cost_usd, cost_today_usd=report.cost_today_usd,
        waiting=report.waiting, in_digest=report.in_digest,
        quiet_start=f"{settings.quiet_start:%H:%M}", quiet_end=f"{settings.quiet_end:%H:%M}",
        in_quiet_hours=settings.in_quiet_hours(now), digest_at=f"{settings.digest_at:%H:%M}",
        next_digest_at=_next_digest(digest, settings.digest_schedule()), quiet_label=report.quiet_hours, quiet_source=report.quiet_source,
        digest_label=report.digest_at, digest_source=settings.digest_source.value,
        triage_model=report.triage_model,
        people=tuple(PersonOverview(name=p.name, reason=p.reason, reasons=p.reasons, sent=p.sent) for p in report.people))
