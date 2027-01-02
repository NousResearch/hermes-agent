"""Grace window for cron failures caused by the gateway's own restart or update.

A job that fires while the gateway is draining, down or coming back is refused before it is
admitted (``Gateway draining: update_paused``, ``Gateway connection failed``, ``Cron admission
missing``). Every frequent job hits that window, so one restart used to post one failure notice
per job, each for a job that ran fine a few minutes later.

The notice for such a failure is withheld only when the job is certain to fire again inside
``cron.restart_failure_grace_minutes`` of its first refusal: that fire either succeeds, and nothing
needed saying, or fails and decides again. Nothing delivers a withheld notice later, so a one-shot,
the last run of a finite job, a paused job and a schedule whose next slot is past the window all
alert at once. Only the notice is held: the run, the failure streak and the incident are recorded as
for any other failure.

Which failures qualify is decided where the fire is refused, never from the error text: the code
that knows the fire was not admitted stamps ``job[NOT_ADMITTED]`` (see ``mark_not_admitted``).
A failure without the stamp alerts at once, whatever its message says, because a run that started
may have had side effects.

A worker that dies before taking its execution (``WORKER_EXIT``) also happens with no restart
involved, so it counts only while the gateway itself has refused some job inside the window.

State lives beside the incidents in ``cron/executions.db``: one row per job holding when its
current run of restart failures began and when the gateway last refused it.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime

from cron import incidents

logger = logging.getLogger(__name__)

DEFAULT_RESTART_FAILURE_GRACE_MINUTES = 30.0  # keep in sync with DEFAULT_CONFIG

# Job-dict stamp: this fire failed before the owner admitted it, so no agent or script ran.
NOT_ADMITTED = "_not_admitted"
GATEWAY_UNAVAILABLE = "gateway_unavailable"  # the gateway refused, was unreachable, or forgot the fire
WORKER_EXIT = "worker_exit"  # the detached worker died before adopting the execution


def mark_not_admitted(job: dict, cause: str) -> None:
    """Stamp ``job`` at a site that knows the fire was never admitted. ``cause`` is
    ``GATEWAY_UNAVAILABLE`` or ``WORKER_EXIT``."""
    job[NOT_ADMITTED] = cause


def grace_seconds() -> float:
    """``cron.restart_failure_grace_minutes`` in seconds; ``0`` (or negative) disables the hold."""
    from cron.jobs import _cron_config_number

    minutes = _cron_config_number(
        "restart_failure_grace_minutes", DEFAULT_RESTART_FAILURE_GRACE_MINUTES, float)
    return max(0.0, minutes) * 60.0


def is_restart_refusal(exc: BaseException) -> bool:
    """True when *exc*, raised while dialling the gateway, is what a restart or update looks like.

    An allowlist: an invalid explicit URL, a protocol mismatch and the ``inaccessible`` and
    ``incompatible`` verdicts need the operator, so they (and anything new) alert at once."""
    from hermes_cli.gateway_client import (
        GatewayConnectError, GatewayControlInterrupted, GatewayUnavailableError)

    if isinstance(exc, GatewayUnavailableError):
        return exc.state in {"absent", "starting", "draining"}
    return isinstance(exc, (GatewayConnectError, GatewayControlInterrupted))


def _fires_again_by(job_id: str, deadline: float) -> bool:
    """True when the stored job is certain to fire again by *deadline* (epoch seconds)."""
    from cron.jobs import _hermes_now, compute_next_run, get_job

    job = get_job(job_id)
    if job is None or not job.get("enabled", True) or job.get("state") == "paused":
        return False
    schedule = job.get("schedule") or {}
    if schedule.get("kind") not in {"cron", "interval"}:
        return False
    repeat = job.get("repeat") or {}
    times = repeat.get("times")
    # This run is not counted yet (``mark_job_run`` follows delivery).
    if times is not None and times > 0 and int(repeat.get("completed") or 0) + 1 >= times:
        return False
    next_run = compute_next_run(schedule, _hermes_now().isoformat(), timezone=job.get("timezone"))
    return next_run is not None and datetime.fromisoformat(next_run).timestamp() <= deadline


def withhold_notice(job: dict) -> bool:
    """True when this failure's notice should be held as restart noise.

    ``job["failure_streak"]`` is the stored count before this run, so ``0`` means the previous run
    succeeded and this failure starts a new run of them.
    """
    cause = job.get(NOT_ADMITTED)
    grace = grace_seconds()
    if cause not in (GATEWAY_UNAVAILABLE, WORKER_EXIT) or grace <= 0:
        return False
    job_id = str(job["id"])
    now = time.time()
    with incidents._transaction() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS cron_restart_holds (
                 job_id             TEXT PRIMARY KEY,
                 started_at         REAL NOT NULL,
                 gateway_refused_at REAL
               )"""
        )
        if cause == WORKER_EXIT and conn.execute(
            "SELECT 1 FROM cron_restart_holds WHERE gateway_refused_at>=?", (now - grace,),
        ).fetchone() is None:
            return False
        row = conn.execute(
            "SELECT started_at, gateway_refused_at FROM cron_restart_holds WHERE job_id=?", (job_id,)
        ).fetchone()
        continues = row is not None and int(job.get("failure_streak") or 0) > 0
        started_at = float(row["started_at"]) if continues else now
        # Only a refusal by the gateway moves this: a worker's death is not evidence of a restart.
        refused_at = now if cause == GATEWAY_UNAVAILABLE else (row["gateway_refused_at"] if row else None)
        conn.execute(
            "INSERT OR REPLACE INTO cron_restart_holds VALUES (?, ?, ?)",
            (job_id, started_at, refused_at),
        )
    if _fires_again_by(job_id, started_at + grace):
        logger.info(
            "Job '%s': holding the failure notice as gateway restart noise (%s, %.0fs into the "
            "%.0fs grace window)", job_id, cause, now - started_at, grace)
        return True
    logger.warning(
        "Job '%s': not admitted, and no further run is due inside the restart grace window; alerting",
        job_id)
    return False
