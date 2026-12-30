"""Protect a cron run's final delivery across a subprocess boundary."""

import os
import sqlite3


def check_subprocess_removal(job_id: str) -> None:
    """A subprocess inherits a run id but cannot set the parent's delivery ContextVar."""
    # A worker's script can itself run another job in-process. Protect both live
    # executions without letting the outer worker mask the inner run's identity.
    for execution_id in {
        # health: allow HX002 -- per-run identity passed across exec, not a configurable setting
        os.environ.get("HERMES_SESSION_CRON_EXECUTION_ID"),
        os.environ.get("_HERMES_CRON_EXTERNAL_WORKER"),
    }:
        if execution_id is not None:
            _check_execution(job_id, execution_id)


def _check_execution(job_id: str, execution_id: str) -> None:
    from cron import executions, jobs
    from hermes_constants import get_hermes_home

    unverifiable = (
        f"Cannot remove job '{job_id}': cannot verify the inherited cron execution "
        "in this profile's ledger. Pause it instead, or remove it from an independent "
        "session after the run finishes.")
    cron_dir = get_hermes_home().resolve() / "cron"
    ledger = executions.EXECUTIONS_FILE or (cron_dir / "executions.db")
    if (not execution_id or jobs._current_cron_store().cron_dir.resolve() != cron_dir
            or ledger.resolve() != cron_dir / "executions.db" or not ledger.is_file()):
        raise ValueError(unverifiable)
    try:
        execution = executions.get_execution(execution_id)
    except (OSError, sqlite3.Error) as exc:
        raise ValueError(unverifiable) from exc
    if execution is None:
        raise ValueError(unverifiable)
    if execution["job_id"] == job_id and execution["status"] in {"claimed", "running"}:
        raise ValueError(
            f"Cannot remove job '{job_id}' from a subprocess of its own run: "
            "removing it would discard this run's final delivery. "
            "Pause it to prevent future runs, then remove it after this run finishes.")
