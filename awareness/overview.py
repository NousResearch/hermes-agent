"""One read of everything a settings page shows about watching: the ``hermes awareness status``
numbers (:func:`awareness.status.status_report`), the ``awareness:`` settings, and per watched account
its watcher job's last check and any broken-watcher notice still open.

The Desktop's ``awareness.status`` RPC answers from here, so it shows the same counts as the CLI.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

__all__ = ["AccountOverview", "AwarenessOverview", "PersonOverview", "StoppingOverview", "awareness_overview"]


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
    # Watched, but its watcher job is missing or disabled (not paused): nothing reads it now.
    inactive: bool = False
    # A legacy (name-keyed) grant only: the connection ids of the accounts whose exact stop disqualified
    # it. Non-empty: it reads nothing until the user watches again, so it stands for no account.
    declined_connections: tuple[str, ...] = ()
    # How it is covered: "feed" (its watcher pulls on a schedule) or "checkin" (no change feed: the
    # read-only check-in looks a few times a day). Evidence only, from ``status_report``.
    coverage: str = ""
    # How often its watcher job actually runs; None for a check-in account (its job reads nothing).
    check_every_minutes: Optional[int] = None
    # The newest change received from it, how it came (push | pull), and what triage made of it.
    last_received: Optional[str] = None
    last_received_via: Optional[str] = None
    last_verdict: Optional[str] = None
    last_reason: Optional[str] = None
    # "registered": the Portal accepted the watch, nothing has arrived by push since; "delivering": a
    # change really arrived by push after that. None: no push. Registration is never shown as realtime.
    push: Optional[str] = None


@dataclass(frozen=True)
class PersonOverview:
    name: str
    reason: str  # English, as `hermes awareness status` says it
    reasons: tuple[str, ...]  # awareness.people.REASON_TEXT codes, for a translated line
    sent: int


@dataclass(frozen=True)
class StoppingOverview:
    connection_id: str
    app: Optional[str]
    # unconfirmed: consent is withdrawn, the Portal has not confirmed the DELETE and Hermes keeps asking.
    state: str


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
    # Of triaged_today, the items a triage call really gave a verdict; the rest were sorted in code.
    triaged_by_model_today: int = 0
    # The model that gave today's verdicts ("" until one did): never a reservation or the configured model.
    sorted_by_model: str = ""
    people: tuple[PersonOverview, ...] = ()  # read-only: who Hermes treats as important, and why
    # Stopped hosted watches the Portal has not confirmed removing (``awareness.push.pending_withdrawals``).
    stopping: tuple[StoppingOverview, ...] = ()
    # MAIN_PROFILE_ONLY in a named profile (turning a watch on is refused there), else "".
    watch_refusal: str = ""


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


def _interval_minutes(job: dict[str, Any]) -> Optional[int]:
    schedule = job.get("schedule") or {}
    minutes = schedule.get("minutes") if schedule.get("kind") == "interval" else None
    return int(minutes) if isinstance(minutes, (int, float)) and minutes > 0 else None


def _account(account, row, broken: dict[str, str], running: frozenset[str]) -> AccountOverview:
    """One watched account, from evidence only. Eligibility is ``running_watches()``'s: a watcher job
    that exists, is enabled and not paused. Paused stays paused; a missing or disabled job is
    ``inactive`` (no cadence, no coverage guessed). "Last checked" is the newest read of THIS account
    that worked (``last_read``/its watcher's tick), never the scheduler's run time: a run whose read
    failed shows as a failed check, with when it last worked."""
    from awareness.watch_jobs import declined_destinations, watcher_job

    job = watcher_job(account) or {}
    declined = tuple(key.partition("@")[2] for key in declined_destinations(account) if "@" in key)
    # A legacy grant an exact stop disqualified reads nothing (``watch_jobs.stands_aside``: no move, no
    # read, until the user watches again): not running, whatever its job says, never on a cadence.
    paused = bool(job) and job.get("state") == "paused" and not declined
    inactive = (account.key not in running and not paused) or bool(declined)
    checkin = row is not None and row.coverage == "checkin"
    read_ok = (row.last_checked or None) if row else None
    ran, ran_status = job.get("last_run_at"), job.get("last_status")
    if not checkin and ran_status == "error" and ran and not (read_ok and _not_before(read_ok, ran)):
        last_check, last_status = ran, "error"  # the newest run failed after the last read that worked
    else:
        last_check, last_status = read_ok, ("ok" if read_ok else None)
    eligible = not (inactive or paused)
    return AccountOverview(
        key=account.key, label=account.label, app=account.app, mcp_server=account.mcp_server,
        connection_id=account.connection_id, seen=row.seen if row else 0, queued=row.queued if row else 0,
        triage_calls=len(row.triage_calls) if row else 0, triaged=row.triaged if row else 0, wakes=len(row.wakes) if row else 0,
        cap_holds=row.cap_holds if row else 0, cost_usd=row.cost_usd if row else 0.0,
        last_check_at=last_check, last_status=last_status, last_ok_at=read_ok,
        paused=paused, inactive=inactive, broken=broken.get(account.key), declined_connections=declined,
        coverage=(row.coverage if row else "") if eligible else "",
        check_every_minutes=_interval_minutes(job) if eligible and not checkin else None,
        last_received=(row.last_received or None) if row else None,
        last_received_via=(row.last_received_via or None) if row else None,
        last_verdict=(row.last_verdict or None) if row else None, last_reason=(row.last_reason or None) if row else None,
        push=(row.push or None) if row and eligible else None)


def _not_before(a: str, b: str) -> bool:
    from datetime import datetime

    try:
        return datetime.fromisoformat(a) >= datetime.fromisoformat(b)
    except ValueError:
        return False


def _stopping() -> tuple[StoppingOverview, ...]:
    from awareness.push import pending_withdrawals

    return tuple(StoppingOverview(connection_id=cid, app=None, state="unconfirmed") for cid in pending_withdrawals())


def awareness_overview(*, now: Optional[datetime] = None) -> AwarenessOverview:
    from awareness.consent import main_profile_refusal, watched_accounts
    from awareness.notices import open_watcher_incidents
    from awareness.settings import awareness_settings
    from awareness.status import status_report
    from awareness.watch_jobs import running_watches
    from awareness.watchers import DEFINITIONS
    from hermes_time import now as _hermes_now
    from tools.connectors.read_allowlist import READ_ALLOWLIST

    now = now or _hermes_now()
    report = status_report(now=now)
    settings = awareness_settings()
    rows = {row.account: row for row in report.accounts}
    # A watcher job names its account by key; the notice text is the failed run's own error.
    broken: dict[str, str] = {}
    for incident in open_watcher_incidents():
        broken.setdefault(incident.account, incident.error)
    accounts = watched_accounts()
    running = running_watches()
    digest = _digest_job() or {}
    return AwarenessOverview(
        accounts=tuple(_account(a, rows.get(a.key), broken, running) for a in accounts),
        # Apps with a change feed, plus apps Hermes can read, which the check-in covers.
        watchable_apps=tuple(sorted({*DEFINITIONS, *READ_ALLOWLIST})),
        wakes_today=report.wakes_today, held_by_cap_today=report.held_by_cap_today,
        triage_calls=report.triage_calls, triaged_today=report.triaged_today,
        total_cost_usd=report.total_cost_usd, cost_today_usd=report.cost_today_usd,
        waiting=report.waiting, in_digest=report.in_digest,
        quiet_start=f"{settings.quiet_start:%H:%M}", quiet_end=f"{settings.quiet_end:%H:%M}",
        in_quiet_hours=settings.in_quiet_hours(now), digest_at=f"{settings.digest_at:%H:%M}",
        next_digest_at=_next_digest(digest, settings.digest_schedule()), quiet_label=report.quiet_hours, quiet_source=report.quiet_source,
        digest_label=report.digest_at, digest_source=settings.digest_source.value,
        triage_model=report.triage_model, triaged_by_model_today=report.triaged_by_model_today,
        sorted_by_model=report.sorted_by_model,
        people=tuple(PersonOverview(name=p.name, reason=p.reason, reasons=p.reasons, sent=p.sent) for p in report.people),
        stopping=_stopping(), watch_refusal=main_profile_refusal() or "")
