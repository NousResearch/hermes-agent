"""Built-in pre-checks: Hermes code an agent job runs in process where another job runs a script file.

A job names one in its ``builtin`` field. Only ``create_job(builtin=...)`` called from Hermes code sets it:
the cronjob tool and the CLI have no such argument, ``update_job`` refuses it, and an unknown name is
rejected. The result is read like a script's (``wakeAgent`` gate, then prompt context). The agent run of
such a job never has tools, whatever the stored job says: the context is text strangers wrote.
"""

from __future__ import annotations

import importlib
from typing import Any, Optional

from agent.message_metadata import DATA_USE
from agent.redact import redact_sensitive_text

# name -> module with ``run_check(job, cancel_event)``, the pre-check's output, and ``run_data_use(execution_id)``,
# what the apps that output came from require of the model reading it.
_CHECKS = {"awareness": "awareness.check", "awareness-asked": "awareness.asked"}


def validate_builtin(name: Optional[str]) -> Optional[str]:
    if name is not None and name not in _CHECKS:
        raise ValueError(f"Unknown built-in check {name!r}.")
    return name


def pre_check_source(job: dict) -> Optional[str]:
    """What runs before the agent: the job's script path, else its built-in check's name."""
    return job.get("script") or job.get("builtin")


def run_builtin(job: dict, cancel_event: Any = None) -> tuple[bool, str]:
    """The check's output. An exception propagates: the fire fails without starting the agent."""
    return True, redact_sensitive_text(_module(job).run_check(job, cancel_event))


def _data_use(job: dict) -> list[str]:
    return sorted(_module(job).run_data_use(str(job.get("execution_id") or ""))) if job.get("builtin") else []


def builtin_turn_fields(job: dict) -> dict[str, Any]:
    """``run_conversation`` arguments for this run: its prompt carries the apps' data-use requirements."""
    requires = _data_use(job)
    return {"persist_user_display_metadata": {DATA_USE: requires}} if requires else {}


def builtin_mirror_fields(job: dict) -> dict[str, Any]:
    """``mirror_to_session`` arguments for the message this run wrote: the chat's next turn sends it to a model too."""
    requires = _data_use(job)
    return {"data_use": requires} if requires else {}


def _module(job: dict) -> Any:
    return importlib.import_module(_CHECKS[validate_builtin(job["builtin"]) or ""])
