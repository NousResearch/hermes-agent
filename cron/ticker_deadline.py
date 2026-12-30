"""Read the next local tick deadline without claiming, advancing or repairing a job."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Iterable, NamedTuple

from agent.estop import is_engaged
from cron import jobs, jobs_time
from cron.constants import FIRE_CLAIM_TTL_SECONDS
from cron.missed_runs import oneshot_expired
from cron.occurrences import completed_occurrence, unclaimed_pending_slot
from cron.scheduler_provider import _profile_cron_scope


class TickerDeadline(NamedTuple):
    at: datetime
    profile: str
    job_id: str


class InvalidDeadline(ValueError):
    """A local scheduling problem safe to describe without job content."""


def _one_shot_pending(job: dict, now: datetime) -> bool:
    """The ticker keeps some records for settlement even when it can never fire them again."""
    claim = job.get("run_claim")
    fire = job.get("fire_claim")
    if (jobs._job_running_in_this_process(str(job.get("id", "")))
            or (claim and jobs._claim_is_live(claim, now, jobs._oneshot_run_claim_ttl_seconds()))
            or jobs._claim_is_live(fire, now, FIRE_CLAIM_TTL_SECONDS)):
        return True
    slot = job.get("next_run_at")
    if not slot:
        # A recoverable record still needs the ticker to persist its deadline.
        return jobs._recoverable_oneshot_run_at(
            job["schedule"], now, last_run_at=job.get("last_run_at"), zone=jobs_time.zone_for_job(job)
        ) is not None
    due = jobs._parse_aware(slot, UTC)
    if due is None or due > now:
        return True
    if (claim or fire) and oneshot_expired(job, due, now):
        return False
    # Unclaimed misses still need the tick that books their missed row. A completed
    # occurrence, however, is skipped forever unless manually triggered again.
    return job.get("manual_run_at") == slot or not completed_occurrence(job, slot, read_only=True)


def earliest_deadline(homes: Iterable[tuple[str, Path]]) -> TickerDeadline | None:
    """Keep the gateway awake when a runnable job has no trustworthy deadline."""
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_for_home

    earliest = None
    now = datetime.now(UTC)
    for profile, home in homes:
        with _profile_cron_scope(home):
            # Match scheduler_tick: both the per-profile and fleet-wide emergency stop
            # suppress dispatch. Recheck on resume and again before committing to sleep.
            if is_engaged() or run_elsewhere_for_home(home) is not None:
                continue
            # Writers replace atomically. Open directly so a permission error
            # cannot look like a missing store, and never create a lock file.
            try:
                data, _ = jobs._parse_jobs_file(jobs._current_cron_store().jobs_file)
            except FileNotFoundError:
                continue
            records = data.get("jobs", []) if isinstance(data, dict) else data
            if not isinstance(records, list):
                raise ValueError("invalid cron store")
            for job in records:
                if not jobs.is_job_runnable(job):
                    continue
                if jobs.is_terminal_job(job) and not jobs._is_recoverable_error_job(job):
                    continue
                if (job.get("schedule") or {}).get("kind") == "once" and not _one_shot_pending(job, now):
                    continue
                # The dispatcher can advance a recurring job before claiming it. Mirror the
                # due scan's recovery order and its interpretation of legacy local wall time.
                job_id = str(job.get("id", "?"))
                slot = unclaimed_pending_slot(job, now) or job.get("next_run_at")
                instant = jobs._parse_aware(slot, UTC)
                if instant is None:
                    raise InvalidDeadline(f"invalid cron deadline (profile {profile!r}, job {job_id!r})")
                if jobs._earlier_error_retry(job, instant, now):
                    # Give the ticker a chance to persist the repair before sleeping.
                    # Otherwise the next legal slot might pass while the host is frozen.
                    instant = now
                if earliest is None or instant < earliest.at:
                    earliest = TickerDeadline(instant, profile, job_id)
    return earliest
