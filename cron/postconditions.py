"""Deterministic postconditions for durable cron outcomes.

The model response is a claim; a cron run is verified only when its declared,
machine-checkable postconditions pass against the saved output artifact.
"""

from pathlib import Path
from typing import Any, Optional


def _conditions(job: dict) -> Optional[list[Any]]:
    verification = job.get("verification")
    if not isinstance(verification, dict):
        return None
    conditions = verification.get("postconditions")
    if not isinstance(conditions, list) or not conditions:
        return None
    return conditions


def verify_job_postconditions(
    job: dict,
    output_file: Optional[str | Path],
    *,
    delivery_error: Optional[str] = None,
) -> dict:
    """Return a durable, fail-closed outcome for a completed cron run."""
    conditions = _conditions(job)
    if conditions is None:
        return {
            "status": "completed_unverified",
            "green": False,
            "claimed": "ok",
            "postconditions": [],
            "reason": "completed without declared machine-checkable postconditions",
        }

    path = Path(output_file) if output_file else None
    results = []
    failures = []
    for raw in conditions:
        if isinstance(raw, str):
            condition = {"type": raw}
        elif isinstance(raw, dict):
            condition = raw
        else:
            condition = {"type": "<malformed>"}
        kind = str(condition.get("type") or "").strip().lower()
        passed = False
        detail = ""
        if kind == "output_file_exists":
            passed = bool(path and path.is_file())
            detail = "durable output file exists"
        elif kind == "output_file_nonempty":
            passed = bool(path and path.is_file() and path.stat().st_size > 0)
            detail = "durable output file is non-empty"
        elif kind == "output_contains":
            needle = str(condition.get("text") or "")
            if path and path.is_file() and needle:
                try:
                    passed = needle in path.read_text(encoding="utf-8")
                except (OSError, UnicodeError):
                    passed = False
            detail = "durable output contains required literal"
        elif kind == "delivery_succeeded":
            passed = delivery_error is None
            detail = "delivery boundary completed without an error"
        else:
            detail = "unsupported postcondition type"

        result = {"type": kind or "<missing>", "passed": passed}
        if detail:
            result["detail"] = detail
        results.append(result)
        if not passed:
            failures.append(result)

    if failures:
        return {
            "status": "verification_failed",
            "green": False,
            "claimed": "ok",
            "postconditions": results,
            "failed_postconditions": failures,
            "reason": "one or more declared postconditions failed",
        }
    return {
        "status": "completed_verified",
        "green": True,
        "claimed": "ok",
        "postconditions": results,
        "reason": "all declared postconditions passed",
    }
