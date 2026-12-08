"""Cron job scheduling for Hermes Agent: scheduled tasks (cron expressions, intervals, one-shot),
self-scheduled reminders, isolated sessions. The gateway daemon (``hermes gateway [install]``) ticks
the scheduler every 60 seconds; a file lock prevents duplicate execution across processes.
"""

# The restart-safe external worker runs as ``-m cron.scheduler``, which executes this package
# first: boot PM dependencies before ``cron.jobs`` reaches a third-party import. A no-op
# unless ``_launch_external_cron_worker`` marked this process. See cron/worker_bootstrap.py.
from cron.worker_bootstrap import worker_bootstrap as _boot_external_worker

_boot_external_worker()

from cron.jobs import (
    create_job,
    get_job,
    list_jobs,
    remove_job,
    update_job,
    pause_job,
    resume_job,
    trigger_job,
    rearm_oneshot,
    JOBS_FILE,
)
from cron.scheduler import tick

# Everything a run does after its body (status + next run, execution ledger, incidents, failure
# copy, response/media repair, the worker's delivery queue) runs minutes after the job started. A
# process spanning an in-place `hermes update` would resolve a first-time import there against the
# NEW file on disk while its cached siblings are OLD (`cannot import name ...`), after the output
# was written and before it was recorded or delivered. Load that tail with the package so it stays
# on the generation this process booted on (tests/cron/test_completion_tail_imports.py).
from cron import (
    delivery_outcome, delivery_queue, incidents, lifecycle_guard, notepad, occurrences, quota_hold,
    scheduler_authority, scheduler_failure_copy, scheduler_hooks, scheduler_worker_failure,
    unreachable_retry,
)
from gateway import media_policy, media_repair, response_filters
from gateway.outbound import send  # explicit `deliver: <platform>:<chat>` targets resolve and send here
from hermes_cli import sqlite_util

__all__ = [
    "JOBS_FILE",
    "create_job",
    "get_job",
    "list_jobs",
    "pause_job",
    "rearm_oneshot",
    "remove_job",
    "resume_job",
    "tick",
    "trigger_job",
    "update_job",
]
