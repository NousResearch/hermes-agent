"""Built-in pre-checks: Hermes code an agent job runs in process where another job runs a script file.

A job names one in its ``builtin`` field. Only ``create_job(builtin=...)`` called from Hermes code sets it:
the cronjob tool and the CLI have no such argument, ``update_job`` refuses it, and an unknown name is
rejected. The result is read like a script's (``wakeAgent`` gate, then prompt context). The agent run of
such a job never has tools, whatever the stored job says: the context is text strangers wrote.
"""

from __future__ import annotations

import importlib
from typing import Any, Optional

from agent.redact import redact_sensitive_text

# name -> "module:function", called with (job, cancel_event) and returning the pre-check's output.
_CHECKS = {"awareness": "awareness.check:run_check"}


def validate_builtin(name: Optional[str]) -> Optional[str]:
    if name is not None and name not in _CHECKS:
        raise ValueError(f"Unknown built-in check {name!r}.")
    return name


def pre_check_source(job: dict) -> Optional[str]:
    """What runs before the agent: the job's script path, else its built-in check's name."""
    return job.get("script") or job.get("builtin")


def run_builtin(job: dict, cancel_event: Any = None) -> tuple[bool, str]:
    """The check's output. An exception propagates: the fire fails without starting the agent."""
    module, _, function = _CHECKS[validate_builtin(job["builtin"]) or ""].partition(":")
    return True, redact_sensitive_text(getattr(importlib.import_module(module), function)(job, cancel_event))
