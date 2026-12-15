"""Manual schedule: a job with no clock at all, run only when someone (or an event) asks.

A paused job can be run on demand too, but pause is a different state: it keeps a clock rule that
resume brings back, and paused jobs refuse event fires (webhook ``cron_job`` routes). A manual job
is enabled, has no time rule and stores ``next_run_at: None`` for good: the due scan never finds
it, resume never invents an overdue run, and a run-now or a webhook event runs it once and leaves
it waiting again. Pausing it still stops event fires, exactly as for a clocked job.
"""
from typing import Any, Optional

KIND = "manual"
NEXT_RUN_TEXT = "only when you run it (no clock)"
_WORDS = frozenset({"manual", "manually", "on demand", "on-demand"})


def parse(schedule: str) -> Optional[dict[str, Any]]:
    """The stored schedule for a manual phrase, else None so the caller tries the clock forms."""
    if " ".join(schedule.lower().split()) not in _WORDS:
        return None
    return {"kind": KIND, "display": "manual"}


def is_manual(job_or_schedule: Any) -> bool:
    """True for a manual job record or schedule dict."""
    if not isinstance(job_or_schedule, dict):
        return False
    schedule = job_or_schedule.get("schedule", job_or_schedule)
    return isinstance(schedule, dict) and schedule.get("kind") == KIND
