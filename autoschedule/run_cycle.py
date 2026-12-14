"""One-shot AutoSchedule cycle for scheduled (cron) runs.

    python -m autoschedule.run_cycle [--dry-run]

Discovers projects and tasks, normalizes and prioritizes them, and plans jobs.
``--dry-run`` stops before the queue write: the safe preview an operator (and a
cron monitor) runs first. A cycle that ends with AutoSchedule disabled by
configuration is a no-op with exit code 0 — the job stays silent until enabled.

For the wiring design (one PAUSED cron script job per config interval, behind
the existing ExecutionConfig gates) see ``autoschedule/CRON_INTEGRATION.md``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):  # executed directly (the cron script job form)
    # sys.path[0] is this package's directory, so `autoschedule.*` would not
    # resolve; the repo root one level up is what an import needs.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autoschedule.models import JobStatus, SchedulerCycle

logger = logging.getLogger(__name__)

JOB_NAME = "autoschedule-cycle"


def run_once(dry_run: bool = False) -> Optional[SchedulerCycle]:
    """Run one planning cycle now; ``None`` when disabled by configuration."""
    from autoschedule.scheduling.scheduler import AutoScheduleScheduler

    scheduler = AutoScheduleScheduler()
    if not scheduler.autoschedule_config.enabled:
        print("autoschedule: disabled by config; nothing to do")
        return None
    return scheduler.run_cycle(dry_run=dry_run)


def format_report(cycle: SchedulerCycle) -> str:
    """Compact, stable one-screen report — the stdout of a script cron job.

    Counts stay in a fixed order and phrasing so a monitor (or a human) can
    diff two runs; failures are listed last and loud.
    """
    lines = [
        f"autoschedule cycle {cycle.cycle_id}: {cycle.status}",
        f"  projects scanned : {cycle.projects_scanned}",
        f"  tasks discovered : {cycle.tasks_discovered}",
        f"  tasks unique     : {cycle.tasks_normalized} "
        f"({cycle.tasks_deduplicated} duplicates merged)",
        f"  jobs queued      : {cycle.jobs_scheduled}",
        f"  jobs planned     : {cycle.jobs_planned} (dry run, not queued)",
    ]
    for error in getattr(cycle, "errors", None) or []:
        lines.append(f"  ERROR: {error}")
    return "\n".join(lines)


def install_cron_job(*, dry_run: bool = True) -> Optional[dict]:
    """Create (or preview) the PAUSED cron script job that runs this module.

    Phase-1 wiring from ``CRON_INTEGRATION.md``: one job, no agent turn, no
    tools, delivered stdout — and PAUSED, because enabling scheduled autonomous
    work stays an explicit operator action (repo policy). Idempotent by name:
    a second call reports the existing job instead of duplicating it.

    Returns the stored job dict, or ``None`` when AutoSchedule is disabled by
    configuration (nothing to schedule) or with ``dry_run=True`` (nothing written).
    """
    from autoschedule.config.schema import load_autoschedule_config
    from cron.jobs import create_job, list_jobs

    config = load_autoschedule_config()
    if not config.enabled:
        print("autoschedule: disabled by config; no cron job to install")
        return None

    interval_minutes = max(1, int(config.scan_interval_minutes))
    schedule = f"every {interval_minutes}m"  # interval form: no croniter needed
    script_path = str(Path(__file__).resolve())

    for job in list_jobs(include_disabled=True):
        if job.get("name") == JOB_NAME:
            # The store records pause state canonically as state/enabled.
            is_paused = job.get("state") == "paused" or not job.get("enabled", True)
            print(
                f"autoschedule: cron job '{JOB_NAME}' already exists "
                f"({'paused' if is_paused else 'active'}); nothing to do"
            )
            return None

    if dry_run:
        print(
            f"autoschedule: would create cron job '{JOB_NAME}' "
            f"({schedule}, no_agent script job, paused) running {script_path}"
        )
        return None

    job = create_job(
        prompt=None,
        script=script_path,
        schedule=schedule,
        name=JOB_NAME,
        no_agent=True,
        enabled_toolsets=[],  # the cycle script runs no agent tools
        paused=True,
        repeat=None,
    )
    print(
        f"autoschedule: created cron job '{JOB_NAME}' (paused) — enable it to start cycles"
    )
    return job


_STATUS_ORDER = (
    JobStatus.PENDING,
    JobStatus.QUEUED,
    JobStatus.RETRYING,
    JobStatus.RUNNING,
    JobStatus.BLOCKED,
    JobStatus.COMPLETED,
    JobStatus.FAILED,
)


def queue_db_path(queue) -> str:
    """The resolved path of the queue this status reads — per-home truth."""
    from autoschedule.paths import hermes_subpath

    return str(hermes_subpath(queue.config.db_path, "autoschedule/jobs.db"))


def format_status(queue) -> str:
    """Read-only operator surface: queue counts + the next runnable job.

    Prints nothing that is not already durable state, and touches no gate:
    an operator can run this any time to see what the scheduler would pick.
    The resolved DB path is first — on a multiplexed host the answer is only
    meaningful once you know WHICH home's queue you are looking at.
    """
    lines = [f"autoschedule queue: {queue_db_path(queue)}"]
    for status in _STATUS_ORDER:
        lines.append(f"  {status.value:<10}: {queue.count_jobs(status)}")
    next_job = queue.get_next_job()
    if next_job is None:
        lines.append("  next runnable: —")
    else:
        lines.append(
            f"  next runnable: {next_job.job_id} "
            f"(task {next_job.task_id}, priority {next_job.priority})"
        )
    return "\n".join(lines)


def format_job(job) -> str:
    """One line per job: why it is stuck is the point, so the error leads.

    Read-only: renders durable fields only. The error (BLOCKED reason, failure
    summary) is truncated to a single line — it is the answer an operator ran
    this command for in the first place.
    """
    line = (
        f"  {job.job_id}  {job.status.value:<9} priority {job.priority:<5} "
        f"task {job.task_id}"
    )
    if job.error:
        error = " ".join(str(job.error).split())  # collapse newlines
        if len(error) > 100:
            error = error[:97] + "..."
        line += f"  error: {error}"
    return line


def format_jobs(jobs) -> str:
    if not jobs:
        return "  (no jobs in the queue)"
    return "\n".join(format_job(job) for job in jobs)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m autoschedule.run_cycle",
        description="Run one AutoSchedule planning cycle (preview with --dry-run).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="plan without writing to the durable job queue",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="install the PAUSED cron script job for this cycle (writes to the cron store)",
    )
    parser.add_argument(
        "--install-dry-run",
        action="store_true",
        help="preview the cron job --install would create, without writing",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="read-only: print queue counts and the next runnable job, then exit",
    )
    parser.add_argument(
        "--jobs",
        action="store_true",
        help="read-only: list recent jobs (all statuses) with their error, then exit",
    )
    parser.add_argument(
        "--health",
        action="store_true",
        help="run the quality gates (ruff check + format, ty) over the package and report",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="cap for --jobs (default 20)",
    )
    args = parser.parse_args(argv)

    if args.health:
        from autoschedule.health import format_health, run_health

        report = run_health(sys.executable)
        print(format_health(report))
        # The exit code is the monitor's contract, same as a failed cycle:
        # a red gate must be able to fail the scheduled run.
        return 0 if report.ok else 1

    if args.status:
        from autoschedule.scheduling.job_queue import get_job_queue

        print(format_status(get_job_queue()))
        return 0

    if args.jobs:
        from autoschedule.scheduling.job_queue import get_job_queue

        queue = get_job_queue()
        print(f"autoschedule jobs: {queue_db_path(queue)}")
        print(format_jobs(queue.list_recent(limit=args.limit)))
        return 0

    if args.install or args.install_dry_run:
        install_cron_job(dry_run=not args.install)
        # Created, already-exists, disabled-by-config and dry-run are all
        # successful outcomes; a broken cron store raises (non-zero exit).
        return 0

    cycle = run_once(dry_run=args.dry_run)
    if cycle is None:
        # Disabled by config: normal, silent no-op for a scheduled run.
        return 0
    print(format_report(cycle))
    # A failed cycle must be loud: surface it to the scheduler's error path.
    return 1 if cycle.status == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
