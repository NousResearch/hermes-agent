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
from typing import Optional

from autoschedule.models import SchedulerCycle

logger = logging.getLogger(__name__)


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
    args = parser.parse_args(argv)

    cycle = run_once(dry_run=args.dry_run)
    if cycle is None:
        # Disabled by config: normal, silent no-op for a scheduled run.
        return 0
    print(format_report(cycle))
    # A failed cycle must be loud: surface it to the scheduler's error path.
    return 1 if cycle.status == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
