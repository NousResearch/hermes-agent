"""Built-in no_agent job runners: Hermes code a cron job runs in process instead of a script file.

A job opts in with the reserved script name ``hermes-builtin:<runner>:<argument>``. The script runner
dispatches it here before any file lookup, inside the job's already-bound profile scope, and treats
the ``(ok, output)`` it returns exactly like a script's (empty output is a silent run, ``ok=False``
is a failed run with incident and alert handling). Runners are named in a table, never looked up
from the job, so a job can only start code listed below.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable, Optional

__all__ = ["BUILTIN_PREFIX", "builtin_runner", "builtin_script"]

BUILTIN_PREFIX = "hermes-builtin:"

# runner name -> "module:function" taking (job, argument) and returning (ok, output).
_RUNNERS: dict[str, str] = {
    "awareness-watch": "awareness.watch_jobs:run_watch_job",
    "awareness-tick": "awareness.pipeline:run_tick_job",
    "awareness-digest": "awareness.pipeline:run_digest_job",
}


def builtin_script(runner: str, argument: str) -> str:
    return f"{BUILTIN_PREFIX}{runner}:{argument}"


def builtin_runner(script: Any) -> Optional[Callable[[dict], tuple[bool, str]]]:
    """The in-process runner for a built-in script name, else None (a real script file)."""
    text = str(script or "")
    if not text.startswith(BUILTIN_PREFIX):
        return None
    name, _, argument = text[len(BUILTIN_PREFIX):].partition(":")
    target = _RUNNERS.get(name)
    if target is None:
        return lambda _job: (False, f"Unknown built-in job {name!r}.")
    module_name, _, function = target.partition(":")
    run = getattr(importlib.import_module(module_name), function)

    def run_and_settle(job: dict) -> tuple[bool, str]:
        ok, output = run(job, argument)
        if ok:
            # A silent success skips the delivery step that resolves incidents for other jobs, so a
            # watcher that recovered would keep its "broken" incident open forever.
            from cron.incidents import close_incidents_for_recovered_job
            close_incidents_for_recovered_job(str(job.get("id") or ""))
        return ok, output

    return run_and_settle
