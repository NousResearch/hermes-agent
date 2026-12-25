"""Optional post-send command for a settled queued cron delivery.

``cron.delivery_outcome.settle_queued_delivery`` calls :func:`notify_delivery` once,
when the execution ledger's ``queued`` handoff settles to its real outcome. The
configured command receives one JSON payload on stdin::

    {"event": "cron_delivery", "job_id": "...", "job_name": "...",
     "execution_id": "...", "execution_started_at": "...",
     "outcome": "delivered|failed|unknown", "finished_at": "..."}

Config (``config.yaml``)::

    cron:
      delivery_hook:
        command: /path/to/executable   # string or argv list
        timeout_seconds: 10            # optional, 1-60, default 10

A bare string/list under ``cron.delivery_hook`` is accepted as the command. The
hook is bookkeeping for consumers that keep their own delivery ledger; it is
best-effort and never changes the recorded outcome or fails the send.
"""
from __future__ import annotations

import json
import logging
import shlex
import subprocess
from typing import Any, Optional

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SECONDS = 10.0
_MAX_TIMEOUT_SECONDS = 60.0
_HOOK_OUTCOMES = ("delivered", "failed", "unknown")


def delivery_hook_config() -> Optional[tuple[list[str], float]]:
    """Return ``(argv, timeout_seconds)`` from ``cron.delivery_hook``, or ``None``."""
    try:
        from hermes_cli.config import load_config

        cfg = load_config() or {}
    except Exception:
        logger.debug("Cron delivery hook: config unavailable", exc_info=True)
        return None
    cron_cfg = cfg.get("cron") if isinstance(cfg, dict) else None
    raw = cron_cfg.get("delivery_hook") if isinstance(cron_cfg, dict) else None
    timeout = _DEFAULT_TIMEOUT_SECONDS
    if isinstance(raw, dict):
        raw_timeout = raw.get("timeout_seconds")
        if isinstance(raw_timeout, (int, float)) and not isinstance(raw_timeout, bool):
            timeout = max(1.0, min(float(raw_timeout), _MAX_TIMEOUT_SECONDS))
        raw = raw.get("command")
    if isinstance(raw, str):
        try:
            argv = shlex.split(raw)
        except ValueError:
            logger.warning("Cron delivery hook: unparseable command in cron.delivery_hook")
            return None
    elif isinstance(raw, list) and all(isinstance(part, str) for part in raw):
        argv = list(raw)
    else:
        return None
    return (argv, timeout) if argv else None


def _delivery_outcome(execution_id: str, ledger_outcome: str) -> tuple[str, Optional[str]]:
    """The queue's terminal status (keeps ``unknown`` distinct) and its finish time."""
    from cron.delivery_queue import get_status

    row = get_status(str(execution_id)) or {}
    status = str(row.get("status") or "")
    outcome = status if status in _HOOK_OUTCOMES else ledger_outcome
    if outcome not in _HOOK_OUTCOMES:
        outcome = "unknown"
    finished_at = row.get("finished_at")
    return outcome, str(finished_at) if finished_at else None


def _job_identity(job_id: str, execution_id: str) -> tuple[Optional[str], Optional[str]]:
    """``(job_name, execution_started_at)`` when the stores can still answer."""
    job_name: Optional[str] = None
    started_at: Optional[str] = None
    try:
        from cron.jobs import get_job

        job = get_job(job_id)
        if isinstance(job, dict) and job.get("name"):
            job_name = str(job["name"])
    except Exception:
        logger.debug("Cron delivery hook: job %s lookup failed", job_id, exc_info=True)
    try:
        from cron.executions import get_execution

        execution = get_execution(execution_id)
        if isinstance(execution, dict):
            raw = execution.get("started_at") or execution.get("claimed_at")
            started_at = str(raw) if raw else None
    except Exception:
        logger.debug("Cron delivery hook: execution %s lookup failed", execution_id, exc_info=True)
    return job_name, started_at


def build_payload(job_id: str, execution_id: str, ledger_outcome: str) -> dict[str, Any]:
    outcome, finished_at = _delivery_outcome(execution_id, ledger_outcome)
    job_name, started_at = _job_identity(job_id, execution_id)
    return {
        "event": "cron_delivery",
        "job_id": str(job_id),
        "job_name": job_name,
        "execution_id": str(execution_id),
        "execution_started_at": started_at,
        "outcome": outcome,
        "finished_at": finished_at,
    }


def notify_delivery(job_id: str, execution_id: str, ledger_outcome: str) -> bool:
    """Run the configured post-send command for one settled delivery.

    Returns True only when a configured command exited 0. Any refusal or failure
    is logged and swallowed: the send's recorded outcome already stands.
    """
    if ledger_outcome == "suppressed":
        return False
    config = delivery_hook_config()
    if config is None:
        return False
    argv, timeout = config
    try:
        payload = build_payload(job_id, execution_id, ledger_outcome)
    except Exception:
        logger.warning("Cron delivery hook %s: payload failed", execution_id, exc_info=True)
        return False
    try:
        proc = subprocess.run(
            argv,
            input=json.dumps(payload).encode("utf-8"),
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        logger.warning("Cron delivery hook %s: timed out after %ss", execution_id, timeout)
        return False
    except OSError:
        logger.warning("Cron delivery hook %s: could not start %s", execution_id, argv[0],
                       exc_info=True)
        return False
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", "replace").strip()[-400:]
        logger.warning("Cron delivery hook %s: exited %s%s", execution_id, proc.returncode,
                       f": {stderr}" if stderr else "")
        return False
    return True
