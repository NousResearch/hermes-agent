"""Protect a cron worker's final delivery across a subprocess boundary."""

import os
import sqlite3


def check_subprocess_removal(job_id: str) -> None:
    """A child inherits the worker id, but cannot set its parent's delivery ContextVar."""
    execution_id = os.environ.get("_HERMES_CRON_EXTERNAL_WORKER")
    if execution_id is None:
        return

    from cron import executions, jobs
    from hermes_constants import get_hermes_home

    unverifiable = (
        f"Cannot remove job '{job_id}': cannot verify the inherited cron worker execution "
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
            f"Cannot remove job '{job_id}' from its running worker subprocess: "
            "removing it would discard this run's final delivery. "
            "Pause it to prevent future runs, then remove it after this run finishes.")
