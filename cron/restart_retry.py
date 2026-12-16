"""Bounded automatic re-runs for a scheduled fire the gateway's own stop cut short.

A gateway stop or restart interrupts every cron run still in flight once its drain gives up
(``mark_running_jobs_interrupted``, called only by gateway shutdown). That booking records the run
failed and ``_advance_after_run`` moves ``next_run_at`` to the schedule's next slot, so the
occurrence the restart killed was simply lost. Chat turns resume on the next boot
(``gateway/session_crash_resume.py``); this is the cron counterpart: the interrupted occurrence is
re-run shortly after the gateway is back, on a short bounded ladder.

The class is deliberately narrow:

* only a scheduled occurrence the gateway's shutdown sweep itself booked interrupted — never a
  person's cancel, an inactivity timeout, a run-now (``extra_fire``/``manual_run_prompt``) or a
  run that ended any other way;
* recurring jobs only (a finite one-shot's dispatch was pre-claimed, #38758), enabled and not
  paused; a job removed meanwhile has no record to re-arm;
* never past the schedule's own next occurrence when that comes sooner (that occurrence IS the
  retry);
* never for a run whose real result is recovered as completed afterwards (``cancel_for_completed``);
* a hard kill (SIGKILL, OOM) books nothing here: its ledger row turns ``unknown`` and canonical
  journal recovery pauses the job (``Canonical cron unknown; no automatic re-execution``) because
  whether its side effects ran is unknowable.

The ladder resets once any run of the job completes normally (``clear_state``); a re-run that the
next restart interrupts again climbs one rung, so a crash loop stops after
``len(RETRY_DELAYS_SECONDS)`` re-runs and the job waits for its next scheduled occurrence. A re-run
re-runs an occurrence that already counted toward ``repeat`` (``ladder_rung``). Separate from the
model-unreachable ladder (``cron/unreachable_retry.py``): its own state key, so neither clobbers the
other's attempt count.

Switched per profile by ``cron.retry_interrupted`` (default true): the profile owning the job's
store first, then the launch profile; an unreadable config.yaml keeps the default (a cron job runs on
its schedule regardless, this only decides whether the interrupted occurrence runs again).
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from cron.constants import is_recurring
from hermes_time import now as _hermes_now

logger = logging.getLogger("cron.scheduler")

# Re-run 1, 5, then 15 minutes after the stop. The gateway is normally back within the first
# rung, so the re-run fires on its first tick; the later rungs only matter when the re-run itself
# is cut short by another restart (a deploy that restarts twice, a crash loop).
RETRY_DELAYS_SECONDS: tuple[int, ...] = (60, 300, 900)

# Persisted on the job while a re-run is pending: {"attempt": <1-based re-runs scheduled>,
# "at": <ISO instant of the pending re-run>, "expr": <cron expression it was planned under>,
# "execution_id": <the interrupted attempt, when it has one>}.
STATE_KEY = "restart_retry"

CONFIG_KEY = "retry_interrupted"


def _configured(home: Path) -> Optional[bool]:
    """*home*'s own ``cron.retry_interrupted``; None when its config.yaml does not set it."""
    from hermes_cli.config_effective import load_user_config_effective
    from utils import is_truthy_value

    loaded = load_user_config_effective(home / "config.yaml", fail_closed=True, backup=False)
    section = loaded.get("cron") if isinstance(loaded, dict) else None
    value = section.get(CONFIG_KEY) if isinstance(section, dict) else None
    return None if value is None else is_truthy_value(value, default=True)


def retry_enabled(home: Optional[Path] = None) -> bool:
    """``cron.retry_interrupted`` for the profile whose cron store is active (or *home*): its own
    config.yaml, else the launch profile's, else on."""
    try:
        from cron.jobs import _current_cron_store
        from hermes_constants import get_routing_process_hermes_home, hermes_home_key

        profile = Path(home) if home is not None else _current_cron_store().cron_dir.parent
        launch = get_routing_process_hermes_home()
        chain = [profile] if hermes_home_key(profile) == hermes_home_key(launch) else [profile, launch]
        for candidate in chain:
            value = _configured(Path(candidate))
            if value is not None:
                return value
    except Exception:  # health: allow BLE001 -- unreadable config keeps the reliability default
        logger.warning("cron.retry_interrupted unreadable; keeping the default (on)", exc_info=True)
    return True


def _label(job: dict[str, Any]) -> Any:
    return job.get("name", job.get("id", "?"))


def clear_state(job: dict[str, Any]) -> None:
    """A run of the job ended some other way than a gateway stop: the ladder resets."""
    job.pop(STATE_KEY, None)


def _ladder_applies(job: dict[str, Any]) -> bool:
    return (is_recurring(job) and job.get("enabled", True) is not False
            and job.get("state") not in ("paused", "completed", "error"))


def plan_retry(job: dict[str, Any], *, execution_id: Optional[str] = None) -> bool:
    """Called under the jobs lock AFTER ``_advance_after_run`` computed the natural ``next_run_at``
    for a scheduled run the gateway stop interrupted. Pulls ``next_run_at`` earlier to the next
    rung when that comes before the natural occurrence. Returns True when a re-run was scheduled;
    otherwise clears the state and leaves the schedule alone."""
    from cron.jobs import _instant_at_or_before, _parse_aware, _seconds_after

    attempt = int((job.get(STATE_KEY) or {}).get("attempt") or 0)
    natural = _parse_aware(job.get("next_run_at"))
    if not _ladder_applies(job) or natural is None:
        clear_state(job)
        return False
    if not retry_enabled():
        logger.info("Job '%s': run interrupted by the gateway stopping; not re-run "
                    "(cron.retry_interrupted is off)", _label(job))
        clear_state(job)
        return False
    if attempt >= len(RETRY_DELAYS_SECONDS):
        logger.warning(
            "Job '%s': interrupted by the gateway stopping again after %d automatic re-runs — "
            "waiting for the scheduled occurrence at %s", _label(job), attempt, job.get("next_run_at"))
        clear_state(job)
        return False
    delay = RETRY_DELAYS_SECONDS[attempt]
    retry_dt = _seconds_after(_hermes_now(), delay)
    if _instant_at_or_before(natural, retry_dt):
        logger.info("Job '%s': run interrupted by the gateway stopping; its next scheduled "
                    "occurrence at %s comes first, so it is not re-run separately",
                    _label(job), job.get("next_run_at"))
        clear_state(job)
        return False
    retry_at = retry_dt.isoformat()
    job[STATE_KEY] = {"attempt": attempt + 1, "at": retry_at,
                      "expr": (job.get("schedule") or {}).get("expr"),
                      **({"execution_id": execution_id} if execution_id else {})}
    job["next_run_at"] = retry_at
    job["state"] = "scheduled"
    logger.info("Job '%s': run interrupted by the gateway stopping — automatic re-run %d/%d in "
                "%ds (at %s)", _label(job), attempt + 1, len(RETRY_DELAYS_SECONDS), delay, retry_at)
    return True


def pending(job: Optional[dict[str, Any]]) -> bool:
    """True while *job*'s ``next_run_at`` is the re-run instant this ladder parked."""
    state = (job or {}).get(STATE_KEY) or {}
    return bool(state.get("at")) and state.get("at") == (job or {}).get("next_run_at")


def is_retry_fire(job: dict[str, Any], next_run: str) -> bool:
    """True for the exact re-run instant parked by ``plan_retry`` (off the cron lattice). The
    expression fingerprint keeps a direct ``jobs.json`` schedule edit from inheriting it."""
    state = job.get(STATE_KEY) or {}
    return state.get("at") == next_run and state.get("expr") == (job.get("schedule") or {}).get("expr")


def is_retry_run(job: dict[str, Any]) -> bool:
    """True when this dispatch snapshot fired the re-run instant: the occurrence already counted."""
    from cron.occurrences import scheduled_instant

    instant = job.get("_scheduled_instant")
    return instant is not None and scheduled_instant((job.get(STATE_KEY) or {}).get("at")) == instant


def cancel_for_completed(job: dict[str, Any], execution_id: Optional[str], now: datetime) -> bool:
    """The interrupted attempt's real result was recovered as a success after all (canonical
    journal recovery): drop its pending re-run and restore the natural schedule. True if changed."""
    state = job.get(STATE_KEY) or {}
    if not execution_id or state.get("execution_id") != execution_id or not pending(job):
        return False
    from cron.jobs import compute_next_run

    natural = compute_next_run(job.get("schedule") or {}, now.isoformat(), timezone=job.get("timezone"))
    clear_state(job)
    if natural:
        job["next_run_at"] = natural
    logger.info("Job '%s': the interrupted run's result was recovered as completed; dropping its "
                "automatic re-run (next run %s)", _label(job), natural)
    return True
