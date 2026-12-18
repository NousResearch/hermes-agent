"""A paused copy of a routine for testing, whose output stays in Runs.

Run now on a routine sends to its real audience. A test copy runs with the same saved setup
(prompt, skills, model, tools, folder, script) but delivers nowhere: ``deliver`` is ``local``,
no origin chat, no failure channel and no session attach. It is created paused and never
scheduled, so it only runs when someone runs it. Nothing else is isolated: its tools can still
change whatever the original's tools can, so callers must not describe it as a sandbox.
The original job is read, never written.
"""

from __future__ import annotations

import copy
import uuid
from typing import Any, Optional

from cron.jobs import _jobs_lock, load_jobs, resolve_job_ref, save_jobs
from hermes_time import now as _hermes_now

TEST_COPY_PAUSED_REASON = "Test copy: output stays in Runs and is not sent anywhere."

# The saved setup a run reads. Everything else on a job is delivery (dropped below) or run
# state (last_*, claims, ledgers, monitor state), which a new job starts without.
_SETUP_KEYS = (
    "prompt", "skills", "skill", "model", "provider", "base_url", "script", "no_agent",
    "monitor_script", "monitor_url", "context_from", "schedule", "schedule_display",
    "enabled_toolsets", "workdir", "reasoning_effort", "interpreter", "timezone",
    "grace_minutes", "catch_up", "wrap_response",
)


def create_test_copy(job_ref: str) -> Optional[dict[str, Any]]:
    """Add a paused, delivery-free copy of *job_ref* and return it (None when not found)."""
    original = resolve_job_ref(job_ref)
    if original is None:
        return None
    now = _hermes_now().isoformat()
    job = {key: copy.deepcopy(original[key]) for key in _SETUP_KEYS if key in original}
    job.update({
        "id": uuid.uuid4().hex[:12],
        "name": f"{original.get('name') or original['id']} (test copy)",
        "repeat": {"times": None, "completed": 0},
        "enabled": False,
        "state": "paused",
        "paused_at": now,
        "paused_reason": TEST_COPY_PAUSED_REASON,
        "created_at": now,
        "next_run_at": None,
        "last_run_at": None,
        "last_status": None,
        "last_error": None,
        "last_delivery_error": None,
        "last_delivery_unverified": None,
        "last_failure": None,
        "failure_streak": 0,
        "monitor_state": None,
        "deliver": "local",
        "origin": None,
        "attach_to_session": False,
        "test_copy_of": original["id"],
    })
    with _jobs_lock():
        save_jobs(load_jobs() + [job])
    return job
